//! Phase J2: Zero-Crate Pure-Rust `x86_64` AVX2+FMA Native Machine-Code JIT Compiler.
//!
//! Compiles any [`FusedRegionIr`] directly into position-independent `x86_64` AVX2+FMA machine
//! code adhering to [`synop_hal::CpuJitEntryFn`] (System V AMD64 ABI), loads it into strict W^X
//! executable pages via `CpuDevice::compile_kernel(KernelSpec::FMT_CPU_JIT_WX)`, and caches
//! compiled kernels by [`FusedRegionIr::structural_fingerprint`] across layers.
//!
//! - Zero external crates (no LLVM, no Cranelift, no `libm` calls).
//! - Inline 8-wide AVX2+FMA vectorized transcendentals (`exp`, `sigmoid`, `silu`, `tanh`,
//!   `gelu`, `softcap`, `act_bwd`) with `< 1e-6` accuracy and exact scalar tail loops.
//! - Supports `Elementwise1D`, `Elementwise2D` (last-dim broadcast), and `RowRmsNormFused`
//!   (multi-output pre-ops + horizontal-sum `rstd` barrier + post-ops).
//! - Graceful portable fallback on non-`x86_64` or CPUs lacking AVX2+FMA.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{
    CompiledKernel, CpuCompiledKernel, CpuIsaLevel, DeviceBuffer, DeviceKind, ExecutionContext,
    IsaCapabilityProbe, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

/// Summary metadata for a compiled native CPU JIT kernel.
#[derive(Clone, Debug)]
pub struct CompiledJitKernelInfo {
    pub fingerprint: u64,
    pub code_bytes: usize,
    pub mapped_bytes: usize,
    pub num_vregs: u16,
    pub spill_slots: usize,
    pub used_native_avx2: bool,
}

/// Process-global cache mapping `FusedRegionIr::structural_fingerprint()` -> compiled `CpuCompiledKernel`.
/// Identical fused patterns across transformer layers compile once and share the same W^X page.
pub struct CpuJitKernelCache {
    entries: RwLock<HashMap<u64, Arc<Box<dyn CompiledKernel>>>>,
}

impl CpuJitKernelCache {
    pub fn global() -> &'static Self {
        static CACHE: OnceLock<CpuJitKernelCache> = OnceLock::new();
        CACHE.get_or_init(|| Self {
            entries: RwLock::new(HashMap::new()),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries.write().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Returns whether the host CPU supports native `x86_64` AVX2+FMA W^X JIT execution.
    pub fn host_supports_native_jit() -> bool {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            let probe = IsaCapabilityProbe::probe();
            matches!(
                probe.active_isa,
                CpuIsaLevel::Avx2Fma | CpuIsaLevel::Avx512F
            )
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            false
        }
    }

    /// Compiles (or fetches from cache) a [`FusedRegionIr`] onto `ctx`'s `CpuDevice` via
    /// `KernelSpec::FMT_CPU_JIT_WX`.
    pub fn get_or_compile(
        &self,
        ctx: &ComputeContext,
        region: &FusedRegionIr,
    ) -> ComputeResult<(Arc<Box<dyn CompiledKernel>>, CompiledJitKernelInfo)> {
        if ctx.device_kind() != DeviceKind::CPU {
            return Err(ComputeError::InvalidArgument(
                "CpuJitKernelCache requires a CPU ComputeContext",
            ));
        }
        let fp = region.structural_fingerprint();
        if let Some(hit) = self
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&fp)
            .cloned()
        {
            let (code_bytes, mapped_bytes) = hit
                .downcast_ref::<CpuCompiledKernel>()
                .map(|k| (k.code_len(), k.mapped_len()))
                .unwrap_or((0, 0));
            let spill_slots = (region.num_vregs as usize).saturating_sub(FAST_VREG_COUNT);
            return Ok((
                hit,
                CompiledJitKernelInfo {
                    fingerprint: fp,
                    code_bytes,
                    mapped_bytes,
                    num_vregs: region.num_vregs,
                    spill_slots,
                    used_native_avx2: true,
                },
            ));
        }

        let code = emit_x86_64_avx2_kernel(region)?;
        let name = format!("synop_jit_x86_{fp:016x}");
        let max_args = (region.external_inputs.len() + region.num_outputs).min(255) as u8;
        let spec = KernelSpec::new(
            &name,
            &name,
            DeviceKind::CPU,
            KernelSpec::FMT_CPU_JIT_WX,
            &code,
        )
        .with_max_args(max_args);

        let compiled = ctx.device().compile_kernel(&spec)?;
        let (code_bytes, mapped_bytes) = compiled
            .downcast_ref::<CpuCompiledKernel>()
            .map(|k| (k.code_len(), k.mapped_len()))
            .unwrap_or((code.len(), 0));
        let arc = Arc::new(compiled);
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(fp, Arc::clone(&arc));

        let spill_slots = (region.num_vregs as usize).saturating_sub(FAST_VREG_COUNT);
        Ok((
            arc,
            CompiledJitKernelInfo {
                fingerprint: fp,
                code_bytes,
                mapped_bytes,
                num_vregs: region.num_vregs,
                spill_slots,
                used_native_avx2: true,
            },
        ))
    }

    /// Executes `region` on `ctx` using the compiled native x86_64 AVX2+FMA W^X kernel when
    /// supported, or falls back transparently to [`FusedRegionIr::eval_cpu_tensors`].
    pub fn execute_region(
        &self,
        ctx: &ComputeContext,
        region: &FusedRegionIr,
        inputs: &[&DenseTensor],
        outputs: &[&DenseTensor],
        allow_parallel: bool,
    ) -> ComputeResult<bool> {
        if !Self::host_supports_native_jit() || ctx.device_kind() != DeviceKind::CPU {
            region.eval_cpu_tensors(inputs, outputs)?;
            return Ok(false);
        }
        let (kernel, _) = self.get_or_compile(ctx, region)?;

        // Pack `[inputs..., outputs...]` DeviceBuffer references for `CpuDevice::launch`.
        let total_bufs = inputs.len() + outputs.len();
        let mut bufs: Vec<&dyn DeviceBuffer> = Vec::with_capacity(total_bufs);
        for t in inputs {
            bufs.push(t.buffer());
        }
        for t in outputs {
            bufs.push(t.buffer());
        }

        let (total_work, grain) = match region.kind {
            FusedRegionKind::Elementwise1D { total_elems } => (total_elems, 4096usize),
            FusedRegionKind::Elementwise2D { rows, cols }
            | FusedRegionKind::RowRmsNormFused { rows, cols } => {
                let target_rows_per_chunk = (4096usize / cols.max(1)).max(1);
                (rows, target_rows_per_chunk)
            }
        };
        if total_work == 0 {
            return Ok(true);
        }

        let grid_x = if allow_parallel && total_work >= grain.saturating_mul(2) {
            total_work.div_ceil(grain).max(1) as u32
        } else {
            1u32
        };
        let block_x = grain.min(u32::MAX as usize) as u32;
        let grid = LaunchGrid::new_1d(grid_x, block_x);
        let args = KernelArgs::new(grid, &bufs, &[]).with_total_elems(total_work);
        let exec_ctx = ExecutionContext::default();
        ctx.device()
            .launch(ctx.stream().as_ref(), kernel.as_ref().as_ref(), &args, &exec_ctx)?;
        Ok(true)
    }
}

// ============================================================================
// Low-Level x86_64 + AVX2 + FMA3 Machine Code Assembler (Zero External Crates)
// ============================================================================

/// Fast register-resident SSA virtual registers (`ymm0..ymm10`).
/// `ymm11` is reserved for Pass 1 `ss` row accumulator; `ymm12..ymm15` are scratch registers.
const FAST_VREG_COUNT: usize = 11;
const YMM_SS_ACC: u8 = 11;
const SCRATCH0: u8 = 12;
const SCRATCH1: u8 = 13;
const SCRATCH2: u8 = 14;
const SCRATCH3: u8 = 15;

/// Stack spill slot layout:
/// - `[rsp + 0..32]`  : dedicated scratch spill slot A (`SPILL_TMP_A`)
/// - `[rsp + 32..64]` : dedicated scratch spill slot B (`SPILL_TMP_B`)
/// - `[rsp + 64 + (vreg - 11)*32]` : spilled virtual registers (`vreg >= 11`)
const SPILL_TMP_A: i32 = 0;
const SPILL_TMP_B: i32 = 32;
const VREG_SPILL_BASE: i32 = 64;

// GPR register IDs (System V AMD64)
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

#[derive(Clone, Copy, Debug)]
struct LabelId(usize);

struct X86Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    /// `(patch_pos_of_rel32, next_rip_after_insn, target_label)`
    branch_fixups: Vec<(usize, usize, LabelId)>,
    /// Deduplicated 32-bit float constants appended after `ret`.
    const_pool: Vec<u32>,
    const_map: HashMap<u32, usize>,
    /// `(patch_pos_of_disp32, next_rip_after_insn, const_pool_index)`
    const_fixups: Vec<(usize, usize, usize)>,
}

impl X86Asm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            labels: Vec::new(),
            branch_fixups: Vec::new(),
            const_pool: Vec::new(),
            const_map: HashMap::new(),
            const_fixups: Vec::new(),
        }
    }

    fn new_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len());
        self.labels.push(None);
        id
    }

    fn bind_label(&mut self, id: LabelId) {
        self.labels[id.0] = Some(self.buf.len());
    }

    fn intern_const(&mut self, bits: u32) -> usize {
        if let Some(&idx) = self.const_map.get(&bits) {
            return idx;
        }
        let idx = self.const_pool.len();
        self.const_pool.push(bits);
        self.const_map.insert(bits, idx);
        idx
    }

    #[inline]
    fn emit_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let val = 0x40
            | ((w as u8) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if val != 0x40 {
            self.emit_u8(val);
        }
    }

    /// Emits 3-byte VEX prefix (`0xC4`).
    #[inline]
    fn vex3(&mut self, reg: u8, index: u8, rm: u8, mm: u8, w: bool, vvvv: u8, l256: bool, pp: u8) {
        let r_bit = (!(reg >> 3)) & 1;
        let x_bit = (!(index >> 3)) & 1;
        let b_bit = (!(rm >> 3)) & 1;
        let b1 = (r_bit << 7) | (x_bit << 6) | (b_bit << 5) | (mm & 0x1F);
        let b2 = ((w as u8) << 7) | (((!vvvv) & 0x0F) << 3) | ((l256 as u8) << 2) | (pp & 0x03);
        self.emit_u8(0xC4);
        self.emit_u8(b1);
        self.emit_u8(b2);
    }

    /// Emits ModRM + optional SIB + disp for `[base + disp]`.
    fn emit_mem_base_disp(&mut self, reg_field: u8, base: u8, disp: i32) {
        let reg3 = reg_field & 7;
        let base3 = base & 7;
        let need_sib = base3 == 4; // RSP or R12
        if disp == 0 && base3 != 5 {
            self.emit_u8((reg3 << 3) | base3);
            if need_sib {
                self.emit_u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(0x40 | (reg3 << 3) | base3);
            if need_sib {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(0x80 | (reg3 << 3) | base3);
            if need_sib {
                self.emit_u8(0x24);
            }
            self.emit_i32(disp);
        }
    }

    /// Emits ModRM + SIB for `[base + index * 4]` (where `index != RSP`).
    fn emit_mem_base_index4(&mut self, reg_field: u8, base: u8, index: u8) {
        debug_assert!(index != RSP);
        let reg3 = reg_field & 7;
        let base3 = base & 7;
        let idx3 = index & 7;
        let sib = (0b10 << 6) | (idx3 << 3) | base3; // scale = 4
        if base3 == 5 {
            // RBP or R13 requires mod=01 + disp8=0
            self.emit_u8(0x40 | (reg3 << 3) | 4);
            self.emit_u8(sib);
            self.emit_u8(0);
        } else {
            self.emit_u8((reg3 << 3) | 4);
            self.emit_u8(sib);
        }
    }

    // ---- GPR instructions ----

    fn push_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + (r & 7));
    }

    fn pop_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + (r & 7));
    }

    fn mov_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn mov_ri64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.emit_u8(0xB8 + (dst & 7));
        self.emit_u64(imm);
    }

    fn xor_rr32(&mut self, r: u8) {
        self.rex(false, r, 0, r);
        self.emit_u8(0x31);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (r & 7));
    }

    fn add_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit_u8(0x01);
        self.emit_u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn add_ri32(&mut self, dst: u8, imm: i32) {
        self.rex(true, 0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_u8(0xC0 | (dst & 7));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_u8(0xC0 | (dst & 7));
            self.emit_i32(imm);
        }
    }

    fn sub_ri32(&mut self, dst: u8, imm: i32) {
        self.rex(true, 0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_u8(0xE8 | (dst & 7));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_u8(0xE8 | (dst & 7));
            self.emit_i32(imm);
        }
    }

    fn and_ri8(&mut self, dst: u8, imm: i8) {
        self.rex(true, 0, 0, dst);
        self.emit_u8(0x83);
        self.emit_u8(0xE0 | (dst & 7));
        self.emit_u8(imm as u8);
    }

    fn imul_rrr(&mut self, dst: u8, src: u8) {
        // dst = dst * src (64-bit)
        self.rex(true, dst, 0, src);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn cmp_rr(&mut self, lhs: u8, rhs: u8) {
        // flags = lhs - rhs
        self.rex(true, rhs, 0, lhs);
        self.emit_u8(0x39);
        self.emit_u8(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }

    fn lea_base_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.emit_u8(0x8D);
        self.emit_mem_base_disp(dst, base, disp);
    }

    fn lea_base_index1(&mut self, dst: u8, base: u8, index: u8) {
        debug_assert!(index != RSP);
        self.rex(true, dst, index, base);
        self.emit_u8(0x8D);
        let reg3 = dst & 7;
        let base3 = base & 7;
        let idx3 = index & 7;
        let sib = (idx3 << 3) | base3; // scale = 1
        if base3 == 5 {
            self.emit_u8(0x40 | (reg3 << 3) | 4);
            self.emit_u8(sib);
            self.emit_u8(0);
        } else {
            self.emit_u8((reg3 << 3) | 4);
            self.emit_u8(sib);
        }
    }

    fn mov_load_ptr(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst, base, disp);
    }

    fn jmp(&mut self, target: LabelId) {
        self.emit_u8(0xE9);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned above (`>`).
    fn ja(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x87);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned above-or-equal (`>=`).
    fn jae(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x83);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned below (`<`).
    fn jb(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x82);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    fn vzeroupper(&mut self) {
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    // ---- AVX / AVX2 / FMA3 instructions ----

    fn vmovups_load_idx4(&mut self, dst: u8, base: u8, idx: u8) {
        self.vex3(dst, idx, base, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x10);
        self.emit_mem_base_index4(dst, base, idx);
    }

    fn vmovups_store_idx4(&mut self, base: u8, idx: u8, src: u8) {
        self.vex3(src, idx, base, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x11);
        self.emit_mem_base_index4(src, base, idx);
    }

    fn vmovss_load_idx4(&mut self, dst: u8, base: u8, idx: u8) {
        self.vex3(dst, idx, base, 0x01, false, 0, false, 0x02);
        self.emit_u8(0x10);
        self.emit_mem_base_index4(dst, base, idx);
    }

    fn vmovss_store_idx4(&mut self, base: u8, idx: u8, src: u8) {
        self.vex3(src, idx, base, 0x01, false, 0, false, 0x02);
        self.emit_u8(0x11);
        self.emit_mem_base_index4(src, base, idx);
    }

    fn vmovaps_load_rsp(&mut self, dst: u8, disp: i32) {
        self.vex3(dst, 0, RSP, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x28);
        self.emit_mem_base_disp(dst, RSP, disp);
    }

    fn vmovaps_store_rsp(&mut self, disp: i32, src: u8) {
        self.vex3(src, 0, RSP, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x29);
        self.emit_mem_base_disp(src, RSP, disp);
    }

    fn vmovaps_rr(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x28);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn vbroadcastss_const(&mut self, dst: u8, bits: u32) {
        let cidx = self.intern_const(bits);
        // VEX.256.66.0F38.W0 18 /r [rip + disp32]
        self.vex3(dst, 0, 0, 0x02, false, 0, true, 0x01);
        self.emit_u8(0x18);
        self.emit_u8(((dst & 7) << 3) | 5);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.const_fixups.push((patch, next, cidx));
    }

    fn vbroadcastss_reg(&mut self, dst: u8, src_xmm: u8) {
        self.vex3(dst, 0, src_xmm, 0x02, false, 0, true, 0x01);
        self.emit_u8(0x18);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src_xmm & 7));
    }

    fn vps_bin(&mut self, opcode: u8, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x01, false, src1, true, 0x00);
        self.emit_u8(opcode);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    fn vaddps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x58, dst, a, b);
    }
    fn vsubps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5C, dst, a, b);
    }
    fn vmulps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x59, dst, a, b);
    }
    fn vdivps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5E, dst, a, b);
    }
    fn vminps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5D, dst, a, b);
    }
    fn vmaxps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5F, dst, a, b);
    }
    fn vandps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x54, dst, a, b);
    }
    fn vxorps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x57, dst, a, b);
    }

    fn vsqrtps(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x51);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `dst = (a > b) ? 0xFFFFFFFF : 0x00000000` (quiet ordered GT, imm8 = 0x1E).
    fn vcmpps_gt(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(dst, 0, b, 0x01, false, a, true, 0x00);
        self.emit_u8(0xC2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (b & 7));
        self.emit_u8(0x1E);
    }

    /// `dst = src1 * dst + src2`
    fn vfmadd213ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xA8);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `dst = src1 * src2 + dst`
    fn vfmadd231ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xB8);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `dst = -(src1 * src2) + dst`
    fn vfnmadd231ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xBC);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// Scalar lane-0 FMA: `dst[0] = src1[0] * src2[0] + dst[0]`.
    fn vfmadd231ss(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, false, 0x01);
        self.emit_u8(0xB9);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `vroundps ymm_dst, ymm_src, 0x08` (round to nearest-even, suppress inexact).
    fn vroundps_nearest(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x03, false, 0, true, 0x01);
        self.emit_u8(0x08);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(0x08);
    }

    /// `vcvttps2dq ymm_dst, ymm_src` (float -> i32 truncation).
    fn vcvttps2dq(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x02);
        self.emit_u8(0x5B);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `vpaddd ymm_dst, ymm_a, ymm_b` (AVX2 8x i32 add).
    fn vpaddd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(dst, 0, b, 0x01, false, a, true, 0x01);
        self.emit_u8(0xFE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    /// `vpslld ymm_dst, ymm_src, imm8` (AVX2 8x i32 shift left logical).
    fn vpslld_imm(&mut self, dst: u8, src: u8, imm8: u8) {
        // VEX.256.66.0F.WIG 72 /6 ib (dst in vvvv, src in rm!)
        self.vex3(0, 0, src, 0x01, false, dst, true, 0x01);
        self.emit_u8(0x72);
        self.emit_u8(0xC0 | (6 << 3) | (src & 7));
        self.emit_u8(imm8);
    }

    /// Horizontal sum of 8 f32 lanes in `acc` into lane 0 of `acc` (clobbers `tmp`).
    fn hsum256_into_lane0(&mut self, acc: u8, tmp: u8) {
        // vextractf128 xmm_tmp, ymm_acc, 1
        self.vex3(acc, 0, tmp, 0x03, false, 0, true, 0x01);
        self.emit_u8(0x19);
        self.emit_u8(0xC0 | ((acc & 7) << 3) | (tmp & 7));
        self.emit_u8(1);
        // vaddps xmm_acc, xmm_acc, xmm_tmp (128-bit)
        self.vex3(acc, 0, tmp, 0x01, false, acc, false, 0x00);
        self.emit_u8(0x58);
        self.emit_u8(0xC0 | ((acc & 7) << 3) | (tmp & 7));
        // vhaddps xmm_acc, xmm_acc, xmm_acc (twice)
        for _ in 0..2 {
            self.vex3(acc, 0, acc, 0x01, false, acc, false, 0x03);
            self.emit_u8(0x7C);
            self.emit_u8(0xC0 | ((acc & 7) << 3) | (acc & 7));
        }
    }

    /// Finalizes branch displacements and appends the RIP-relative constant pool.
    fn finish(mut self) -> ComputeResult<Vec<u8>> {
        // Align constant pool to 4 bytes after `ret`.
        while self.buf.len() % 4 != 0 {
            self.emit_u8(0x90); // NOP
        }
        let pool_base = self.buf.len();
        for &bits in &self.const_pool {
            self.buf.extend_from_slice(&bits.to_le_bytes());
        }

        // Patch relative branches.
        for (patch, next_rip, lbl) in self.branch_fixups {
            let target = self.labels[lbl.0].ok_or(ComputeError::InvalidArgument(
                "x86_jit: unresolved branch label",
            ))?;
            let rel = (target as isize - next_rip as isize) as i32;
            self.buf[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
        }

        // Patch RIP-relative constant pool loads.
        for (patch, next_rip, cidx) in self.const_fixups {
            let target = pool_base + cidx * 4;
            let rel = (target as isize - next_rip as isize) as i32;
            self.buf[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
        }

        Ok(self.buf)
    }
}

// ============================================================================
// High-Level Region Lowering -> x86_64 AVX2+FMA Machine Code
// ============================================================================

struct JitEmitter<'a> {
    asm: X86Asm,
    region: &'a FusedRegionIr,
}

impl<'a> JitEmitter<'a> {
    fn new(region: &'a FusedRegionIr) -> Self {
        Self {
            asm: X86Asm::new(),
            region,
        }
    }

    #[inline]
    fn vreg_spill_offset(vreg: u16) -> i32 {
        VREG_SPILL_BASE + ((vreg as usize - FAST_VREG_COUNT) as i32) * 32
    }

    /// Returns the physical YMM register holding `vreg`, loading from stack into `fallback` if spilled.
    fn read_vreg(&mut self, vreg: u16, fallback: u8) -> u8 {
        if (vreg as usize) < FAST_VREG_COUNT {
            vreg as u8
        } else {
            self.asm
                .vmovaps_load_rsp(fallback, Self::vreg_spill_offset(vreg));
            fallback
        }
    }

    /// Returns the destination YMM register to write `vreg` into (`vreg` if fast, else `fallback`).
    #[inline]
    fn dst_vreg(vreg: u16, fallback: u8) -> u8 {
        if (vreg as usize) < FAST_VREG_COUNT {
            vreg as u8
        } else {
            fallback
        }
    }

    /// Commits `written_reg` to stack if `vreg` is spilled.
    fn commit_vreg(&mut self, vreg: u16, written_reg: u8) {
        if (vreg as usize) >= FAST_VREG_COUNT {
            self.asm
                .vmovaps_store_rsp(Self::vreg_spill_offset(vreg), written_reg);
        }
    }

    /// Inline accurate AVX2+FMA `exp(src) -> dst` (clobbers `SCRATCH0..SCRATCH3`, preserves `vreg 0..10`).
    /// Note: `src` may equal `dst` or any `SCRATCH*`.
    fn emit_exp_inline(&mut self, dst: u8, src: u8) {
        // Copy input to SCRATCH0 so `src` is never mutated if it's a live vreg.
        self.asm.vmovaps_rr(SCRATCH0, src);

        // Clamp to [-88.37626, 88.37626]
        self.asm
            .vbroadcastss_const(SCRATCH1, (-88.376_26_f32).to_bits());
        self.asm.vmaxps(SCRATCH0, SCRATCH0, SCRATCH1);
        self.asm
            .vbroadcastss_const(SCRATCH1, 88.376_26_f32.to_bits());
        self.asm.vminps(SCRATCH0, SCRATCH0, SCRATCH1);

        // n = round_nearest(x * log2(e)) -> SCRATCH1
        self.asm
            .vbroadcastss_const(SCRATCH2, core::f32::consts::LOG2_E.to_bits());
        self.asm.vmulps(SCRATCH1, SCRATCH0, SCRATCH2);
        self.asm.vroundps_nearest(SCRATCH1, SCRATCH1);

        // Cody-Waite range reduction: r = x - n * ln2_hi - n * ln2_lo -> SCRATCH0
        // Exact dyadic split: ln2_hi = 0.693359375 (0x3F318000), ln2_lo = -2.12194440e-4.
        self.asm
            .vbroadcastss_const(SCRATCH2, 0.693_359_375_f32.to_bits());
        self.asm.vfnmadd231ps(SCRATCH0, SCRATCH1, SCRATCH2);
        self.asm
            .vbroadcastss_const(SCRATCH2, (-2.121_944_4e-4_f32).to_bits());
        self.asm.vfnmadd231ps(SCRATCH0, SCRATCH1, SCRATCH2);

        // Degree-6 Horner polynomial for exp(r) in SCRATCH2 (max err < 2e-7 on [-0.347, 0.347]):
        // p = ((((((c6*r + c5)*r + c4)*r + c3)*r + c2)*r + 1.0)*r + 1.0)
        self.asm
            .vbroadcastss_const(SCRATCH2, (1.0f32 / 720.0).to_bits());
        self.asm
            .vbroadcastss_const(SCRATCH3, (1.0f32 / 120.0).to_bits());
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);

        self.asm
            .vbroadcastss_const(SCRATCH3, (1.0f32 / 24.0).to_bits());
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);

        self.asm
            .vbroadcastss_const(SCRATCH3, (1.0f32 / 6.0).to_bits());
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);

        self.asm.vbroadcastss_const(SCRATCH3, 0.5f32.to_bits());
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);

        self.asm.vbroadcastss_const(SCRATCH3, 1.0f32.to_bits());
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);
        self.asm.vfmadd213ps(SCRATCH2, SCRATCH0, SCRATCH3);

        // Scale by 2^n: int(n) + 127 << 23 -> SCRATCH1
        self.asm.vcvttps2dq(SCRATCH1, SCRATCH1);
        self.asm.vbroadcastss_const(SCRATCH3, 127u32); // i32 constant 127!
        self.asm.vpaddd(SCRATCH1, SCRATCH1, SCRATCH3);
        self.asm.vpslld_imm(SCRATCH1, SCRATCH1, 23);

        // dst = p * 2^n
        self.asm.vmulps(dst, SCRATCH2, SCRATCH1);
    }

    /// Inline accurate AVX2+FMA `sigmoid(src) -> dst`: `1.0 / (1.0 + exp(-src))`.
    /// Safe even when `src == SCRATCH0`.
    fn emit_sigmoid_inline(&mut self, dst: u8, src: u8) {
        self.asm.vbroadcastss_const(SCRATCH1, 0x8000_0000u32);
        self.asm.vxorps(SCRATCH0, src, SCRATCH1); // -x
        self.emit_exp_inline(SCRATCH0, SCRATCH0);
        self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
        self.asm.vaddps(SCRATCH0, SCRATCH0, SCRATCH1);
        self.asm.vdivps(dst, SCRATCH1, SCRATCH0);
    }

    /// Inline accurate AVX2+FMA `tanh(src) -> dst`:
    /// `sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))` (clamped `|x| <= 10`).
    fn emit_tanh_inline(&mut self, dst: u8, src: u8) {
        // Save sign bit of `src` in SPILL_TMP_A (`src & 0x8000_0000`).
        self.asm.vbroadcastss_const(SCRATCH1, 0x8000_0000u32);
        self.asm.vandps(SCRATCH2, src, SCRATCH1);
        self.asm.vmovaps_store_rsp(SPILL_TMP_A, SCRATCH2);

        // |x| = src & 0x7FFF_FFFF, clamped to 10.0, then * -2.0 -> SCRATCH0
        self.asm.vbroadcastss_const(SCRATCH1, 0x7FFF_FFFFu32);
        self.asm.vandps(SCRATCH0, src, SCRATCH1);
        self.asm.vbroadcastss_const(SCRATCH1, 10.0f32.to_bits());
        self.asm.vminps(SCRATCH0, SCRATCH0, SCRATCH1);
        self.asm.vbroadcastss_const(SCRATCH1, (-2.0f32).to_bits());
        self.asm.vmulps(SCRATCH0, SCRATCH0, SCRATCH1);

        // e = exp(-2|x|) -> SCRATCH0
        self.emit_exp_inline(SCRATCH0, SCRATCH0);

        // mag = (1 - e) / (1 + e)
        self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
        self.asm.vsubps(SCRATCH2, SCRATCH1, SCRATCH0);
        self.asm.vaddps(SCRATCH3, SCRATCH1, SCRATCH0);
        self.asm.vdivps(SCRATCH0, SCRATCH2, SCRATCH3);

        // Restore sign bit
        self.asm.vmovaps_load_rsp(SCRATCH1, SPILL_TMP_A);
        self.asm.vxorps(dst, SCRATCH0, SCRATCH1);
    }

    /// Emits a slice of [`FusedMicroOp`] for either vector (8-wide `vmovups`) or scalar (1-wide
    /// `vmovss`) iteration.
    fn emit_micro_ops(
        &mut self,
        ops: &[FusedMicroOp],
        vector: bool,
        store_enabled: bool,
        flat_idx_gpr: u8,
        col_idx_gpr: u8,
    ) {
        let num_inputs = self.region.external_inputs.len();
        for &op in ops {
            match op {
                FusedMicroOp::LoadInput {
                    dst,
                    in_idx,
                    broadcast_last_dim,
                } => {
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    let idx_reg = if broadcast_last_dim {
                        col_idx_gpr
                    } else {
                        flat_idx_gpr
                    };
                    self.asm.mov_load_ptr(RAX, R12, (in_idx as i32) * 8);
                    if vector {
                        self.asm.vmovups_load_idx4(d, RAX, idx_reg);
                    } else {
                        self.asm.vmovss_load_idx4(d, RAX, idx_reg);
                    }
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::ConstF32 { dst, bits } => {
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vbroadcastss_const(d, bits);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Add { dst, a, b } => {
                    let ra = self.read_vreg(a, SCRATCH0);
                    let rb = self.read_vreg(b, SCRATCH1);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vaddps(d, ra, rb);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Sub { dst, a, b } => {
                    let ra = self.read_vreg(a, SCRATCH0);
                    let rb = self.read_vreg(b, SCRATCH1);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vsubps(d, ra, rb);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Mul { dst, a, b } => {
                    let ra = self.read_vreg(a, SCRATCH0);
                    let rb = self.read_vreg(b, SCRATCH1);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vmulps(d, ra, rb);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Div { dst, a, b } => {
                    let ra = self.read_vreg(a, SCRATCH0);
                    let rb = self.read_vreg(b, SCRATCH1);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vdivps(d, ra, rb);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Fma { dst, a, b, c } => {
                    let ra = self.read_vreg(a, SCRATCH0);
                    let rb = self.read_vreg(b, SCRATCH1);
                    let rc = self.read_vreg(c, SCRATCH2);
                    let d = Self::dst_vreg(dst, SCRATCH3);
                    // Use `vfmadd231ps`: `d = ra * rb + rc` by copying `rc -> d` first!
                    // Guard against `d == ra` or `d == rb` by using `SCRATCH3` if aliasing.
                    if d == ra || d == rb {
                        self.asm.vmovaps_rr(SCRATCH3, rc);
                        self.asm.vfmadd231ps(SCRATCH3, ra, rb);
                        self.asm.vmovaps_rr(d, SCRATCH3);
                    } else {
                        self.asm.vmovaps_rr(d, rc);
                        self.asm.vfmadd231ps(d, ra, rb);
                    }
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Neg { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, 0x8000_0000u32);
                    self.asm.vxorps(d, rx, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Abs { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, 0x7FFF_FFFFu32);
                    self.asm.vandps(d, rx, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Sqrt { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vsqrtps(d, rx);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, eps_bits);
                    self.asm.vaddps(SCRATCH0, rx, SCRATCH1);
                    self.asm.vsqrtps(SCRATCH0, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
                    self.asm.vdivps(d, SCRATCH1, SCRATCH0);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Exp { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.emit_exp_inline(d, rx);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Tanh { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.emit_tanh_inline(d, rx);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Sigmoid { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.emit_sigmoid_inline(d, rx);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Relu { dst, x } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vxorps(SCRATCH1, SCRATCH1, SCRATCH1);
                    self.asm.vmaxps(d, rx, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Silu { dst, x } => {
                    // Save x in SPILL_TMP_B if `x` is spilled or aliases `dst`.
                    let rx = self.read_vreg(x, SCRATCH0);
                    self.asm.vmovaps_store_rsp(SPILL_TMP_B, rx);
                    self.emit_sigmoid_inline(SCRATCH0, rx);
                    self.asm.vmovaps_load_rsp(SCRATCH1, SPILL_TMP_B);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vmulps(d, SCRATCH1, SCRATCH0);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Gelu { dst, x } => {
                    // 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x^3)))
                    let rx = self.read_vreg(x, SCRATCH0);
                    self.asm.vmovaps_store_rsp(SPILL_TMP_B, rx);
                    // inner = k * x * (1 + 0.044715 * x^2)
                    self.asm.vmulps(SCRATCH1, rx, rx); // x^2
                    self.asm
                        .vbroadcastss_const(SCRATCH2, 0.044_715_f32.to_bits());
                    self.asm.vbroadcastss_const(SCRATCH3, 1.0f32.to_bits());
                    self.asm.vfmadd213ps(SCRATCH1, SCRATCH2, SCRATCH3); // 1 + 0.044715 * x^2
                    self.asm.vmulps(SCRATCH1, SCRATCH1, rx); // x + 0.044715 * x^3
                    self.asm
                        .vbroadcastss_const(SCRATCH2, 0.797_884_56_f32.to_bits());
                    self.asm.vmulps(SCRATCH0, SCRATCH1, SCRATCH2);
                    // t = tanh(inner) -> SCRATCH0
                    self.emit_tanh_inline(SCRATCH0, SCRATCH0);
                    // 0.5 * x * (1 + t)
                    self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
                    self.asm.vaddps(SCRATCH0, SCRATCH0, SCRATCH1);
                    self.asm.vbroadcastss_const(SCRATCH1, 0.5f32.to_bits());
                    self.asm.vmulps(SCRATCH0, SCRATCH0, SCRATCH1);
                    self.asm.vmovaps_load_rsp(SCRATCH1, SPILL_TMP_B);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vmulps(d, SCRATCH0, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Softcap { dst, x, cap_bits } => {
                    // cap * tanh(x * (1 / cap))
                    let cap = f32::from_bits(cap_bits);
                    let inv_cap = 1.0f32 / cap;
                    let rx = self.read_vreg(x, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, inv_cap.to_bits());
                    self.asm.vmulps(SCRATCH0, rx, SCRATCH1);
                    self.emit_tanh_inline(SCRATCH0, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, cap_bits);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vmulps(d, SCRATCH0, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::Clamp {
                    dst,
                    x,
                    min_bits,
                    max_bits,
                } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    self.asm.vbroadcastss_const(SCRATCH1, min_bits);
                    self.asm.vmaxps(SCRATCH0, rx, SCRATCH1);
                    self.asm.vbroadcastss_const(SCRATCH1, max_bits);
                    self.asm.vminps(d, SCRATCH0, SCRATCH1);
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::ActBwd { dst, dy, x, op_tag } => {
                    let rx = self.read_vreg(x, SCRATCH0);
                    self.asm.vmovaps_store_rsp(SPILL_TMP_B, rx);
                    let d = Self::dst_vreg(dst, SCRATCH0);
                    match op_tag {
                        0 => {
                            // ReLU bwd: (x > 0) ? dy : 0
                            self.asm.vxorps(SCRATCH1, SCRATCH1, SCRATCH1);
                            self.asm.vcmpps_gt(SCRATCH0, rx, SCRATCH1);
                            let rdy = self.read_vreg(dy, SCRATCH1);
                            self.asm.vandps(d, rdy, SCRATCH0);
                        }
                        2 => {
                            // SiLU bwd: dy * (s + x * s * (1 - s))
                            self.emit_sigmoid_inline(SCRATCH0, rx); // s
                            self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
                            self.asm.vsubps(SCRATCH1, SCRATCH1, SCRATCH0); // 1 - s
                            self.asm.vmovaps_load_rsp(SCRATCH2, SPILL_TMP_B); // x
                            self.asm.vmulps(SCRATCH1, SCRATCH1, SCRATCH2); // x * (1 - s)
                            self.asm.vfmadd213ps(SCRATCH1, SCRATCH0, SCRATCH0); // s * x*(1-s) + s
                            let rdy = self.read_vreg(dy, SCRATCH2);
                            self.asm.vmulps(d, rdy, SCRATCH1);
                        }
                        3 => {
                            // Sigmoid bwd: dy * s * (1 - s)
                            self.emit_sigmoid_inline(SCRATCH0, rx);
                            self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
                            self.asm.vsubps(SCRATCH1, SCRATCH1, SCRATCH0);
                            self.asm.vmulps(SCRATCH0, SCRATCH0, SCRATCH1);
                            let rdy = self.read_vreg(dy, SCRATCH1);
                            self.asm.vmulps(d, rdy, SCRATCH0);
                        }
                        4 => {
                            // Tanh bwd: dy * (1 - t^2)
                            self.emit_tanh_inline(SCRATCH0, rx);
                            self.asm.vbroadcastss_const(SCRATCH1, 1.0f32.to_bits());
                            self.asm.vfnmadd231ps(SCRATCH1, SCRATCH0, SCRATCH0); // 1 - t^2
                            let rdy = self.read_vreg(dy, SCRATCH2);
                            self.asm.vmulps(d, rdy, SCRATCH1);
                        }
                        _ => {
                            // GELU bwd: dy * (0.5*(1+t) + 0.5*x*(1-t^2)*k*(1 + 3*0.044715*x^2))
                            self.asm.vmulps(SCRATCH1, rx, rx); // x^2
                            self.asm
                                .vbroadcastss_const(SCRATCH2, 0.044_715_f32.to_bits());
                            self.asm.vbroadcastss_const(SCRATCH3, 1.0f32.to_bits());
                            self.asm.vfmadd213ps(SCRATCH1, SCRATCH2, SCRATCH3);
                            self.asm.vmulps(SCRATCH1, SCRATCH1, rx);
                            self.asm
                                .vbroadcastss_const(SCRATCH2, 0.797_884_56_f32.to_bits());
                            self.asm.vmulps(SCRATCH0, SCRATCH1, SCRATCH2);
                            // t = tanh(inner) -> SCRATCH0 (note: emit_tanh_inline uses SPILL_TMP_A)
                            self.emit_tanh_inline(SCRATCH0, SCRATCH0);
                            // Save t in SPILL_TMP_A
                            self.asm.vmovaps_store_rsp(SPILL_TMP_A, SCRATCH0);
                            // Compute d_inner = k * (1 + 3*0.044715*x^2) in SCRATCH1
                            self.asm.vmovaps_load_rsp(SCRATCH2, SPILL_TMP_B); // x
                            self.asm.vmulps(SCRATCH1, SCRATCH2, SCRATCH2); // x^2
                            self.asm
                                .vbroadcastss_const(SCRATCH3, (3.0f32 * 0.044_715).to_bits());
                            self.asm.vbroadcastss_const(SCRATCH0, 1.0f32.to_bits());
                            self.asm.vfmadd213ps(SCRATCH1, SCRATCH3, SCRATCH0);
                            self.asm
                                .vbroadcastss_const(SCRATCH3, 0.797_884_56_f32.to_bits());
                            self.asm.vmulps(SCRATCH1, SCRATCH1, SCRATCH3); // d_inner
                            // term2 = 0.5 * x * (1 - t^2) * d_inner
                            self.asm.vmovaps_load_rsp(SCRATCH3, SPILL_TMP_A); // t
                            self.asm.vbroadcastss_const(SCRATCH0, 1.0f32.to_bits());
                            self.asm.vfnmadd231ps(SCRATCH0, SCRATCH3, SCRATCH3); // 1 - t^2
                            self.asm.vmulps(SCRATCH1, SCRATCH1, SCRATCH0);
                            self.asm.vmulps(SCRATCH1, SCRATCH1, SCRATCH2); // * x
                            self.asm.vbroadcastss_const(SCRATCH0, 0.5f32.to_bits());
                            self.asm.vmulps(SCRATCH1, SCRATCH1, SCRATCH0); // term2
                            // term1 = 0.5 * (1 + t) -> SCRATCH0 * (1 + t)
                            self.asm.vbroadcastss_const(SCRATCH2, 1.0f32.to_bits());
                            self.asm.vaddps(SCRATCH2, SCRATCH2, SCRATCH3);
                            self.asm.vfmadd231ps(SCRATCH1, SCRATCH0, SCRATCH2); // deriv
                            let rdy = self.read_vreg(dy, SCRATCH2);
                            self.asm.vmulps(d, rdy, SCRATCH1);
                        }
                    }
                    self.commit_vreg(dst, d);
                }
                FusedMicroOp::StoreOutput { out_idx, src } => {
                    if store_enabled {
                        let rs = self.read_vreg(src, SCRATCH0);
                        let slot = num_inputs + (out_idx as usize);
                        self.asm.mov_load_ptr(RAX, R12, (slot as i32) * 8);
                        if vector {
                            self.asm.vmovups_store_idx4(RAX, flat_idx_gpr, rs);
                        } else {
                            self.asm.vmovss_store_idx4(RAX, flat_idx_gpr, rs);
                        }
                    }
                }
                FusedMicroOp::RowRmsRstd { .. } => {}
            }
        }
    }

    fn emit_function(mut self) -> ComputeResult<Vec<u8>> {
        // ---- Function Prologue (System V AMD64 ABI) ----
        // rdi=bufs, rsi=scalars, rdx=begin, rcx=end
        self.asm.push_reg(RBP);
        self.asm.mov_rr(RBP, RSP);
        self.asm.push_reg(RBX);
        self.asm.push_reg(R12);
        self.asm.push_reg(R13);
        self.asm.push_reg(R14);
        self.asm.push_reg(R15);
        self.asm.and_ri8(RSP, -32);

        let extra_spills = (self.region.num_vregs as usize).saturating_sub(FAST_VREG_COUNT);
        let frame_bytes = (VREG_SPILL_BASE as usize + extra_spills * 32).next_multiple_of(32);
        self.asm.sub_ri32(RSP, frame_bytes as i32);

        self.asm.mov_rr(R12, RDI); // bufs
        self.asm.mov_rr(R13, RSI); // scalars
        self.asm.mov_rr(R14, RDX); // begin
        self.asm.mov_rr(R15, RCX); // end

        let lbl_done = self.asm.new_label();
        self.asm.cmp_rr(R14, R15);
        self.asm.jae(lbl_done);

        let ops = self.region.ops.clone();
        match self.region.kind {
            FusedRegionKind::Elementwise1D { .. } => {
                let lbl_vec = self.asm.new_label();
                let lbl_tail = self.asm.new_label();

                self.asm.bind_label(lbl_vec);
                self.asm.lea_base_disp(RCX, R14, 8);
                self.asm.cmp_rr(RCX, R15);
                self.asm.ja(lbl_tail);
                self.emit_micro_ops(&ops, true, true, R14, R14);
                self.asm.add_ri32(R14, 8);
                self.asm.jmp(lbl_vec);

                self.asm.bind_label(lbl_tail);
                self.asm.cmp_rr(R14, R15);
                self.asm.jae(lbl_done);
                self.emit_micro_ops(&ops, false, true, R14, R14);
                self.asm.add_ri32(R14, 1);
                self.asm.jmp(lbl_tail);
            }
            FusedRegionKind::Elementwise2D { cols, .. } => {
                // r10 = cols, r8 = begin * cols, r14 = row, r15 = end_row
                self.asm.mov_ri64(R10, cols as u64);
                self.asm.mov_rr(R8, R14);
                self.asm.imul_rrr(R8, R10);

                let lbl_row = self.asm.new_label();
                let lbl_vec = self.asm.new_label();
                let lbl_tail = self.asm.new_label();
                let lbl_row_next = self.asm.new_label();

                self.asm.bind_label(lbl_row);
                self.asm.xor_rr32(RBX); // col = 0

                self.asm.bind_label(lbl_vec);
                self.asm.lea_base_disp(RCX, RBX, 8);
                self.asm.cmp_rr(RCX, R10);
                self.asm.ja(lbl_tail);
                self.asm.lea_base_index1(R9, R8, RBX); // flat_idx = row_base + col
                self.emit_micro_ops(&ops, true, true, R9, RBX);
                self.asm.add_ri32(RBX, 8);
                self.asm.jmp(lbl_vec);

                self.asm.bind_label(lbl_tail);
                self.asm.cmp_rr(RBX, R10);
                self.asm.jae(lbl_row_next);
                self.asm.lea_base_index1(R9, R8, RBX);
                self.emit_micro_ops(&ops, false, true, R9, RBX);
                self.asm.add_ri32(RBX, 1);
                self.asm.jmp(lbl_tail);

                self.asm.bind_label(lbl_row_next);
                self.asm.add_rr(R8, R10);
                self.asm.add_ri32(R14, 1);
                self.asm.cmp_rr(R14, R15);
                self.asm.jb(lbl_row);
            }
            FusedRegionKind::RowRmsNormFused { cols, .. } => {
                let Some((pre_slice, barrier, post_slice)) = self.region.split_rms_barrier() else {
                    return Err(ComputeError::InvalidArgument(
                        "RowRmsNormFused missing RowRmsRstd barrier",
                    ));
                };
                let pre_ops = pre_slice.to_vec();
                let post_ops = post_slice.to_vec();
                let FusedMicroOp::RowRmsRstd {
                    dst: rstd_vreg,
                    x: rms_in_vreg,
                    eps_bits,
                } = barrier
                else {
                    unreachable!()
                };

                self.asm.mov_ri64(R10, cols as u64);
                self.asm.mov_rr(R8, R14);
                self.asm.imul_rrr(R8, R10);

                let lbl_row = self.asm.new_label();
                let lbl_p1_vec = self.asm.new_label();
                let lbl_p1_tail_entry = self.asm.new_label();
                let lbl_p1_tail = self.asm.new_label();
                let lbl_p2_entry = self.asm.new_label();
                let lbl_p2_vec = self.asm.new_label();
                let lbl_p2_tail = self.asm.new_label();
                let lbl_row_next = self.asm.new_label();

                self.asm.bind_label(lbl_row);

                // ---- Pass 1: Pre-ops + sum(x^2) into YMM_SS_ACC ----
                self.asm.vxorps(YMM_SS_ACC, YMM_SS_ACC, YMM_SS_ACC);
                self.asm.xor_rr32(RBX); // col = 0

                self.asm.bind_label(lbl_p1_vec);
                self.asm.lea_base_disp(RCX, RBX, 8);
                self.asm.cmp_rr(RCX, R10);
                self.asm.ja(lbl_p1_tail_entry);
                self.asm.lea_base_index1(R9, R8, RBX);
                self.emit_micro_ops(&pre_ops, true, true, R9, RBX);
                let rx_v = self.read_vreg(rms_in_vreg, SCRATCH0);
                self.asm.vfmadd231ps(YMM_SS_ACC, rx_v, rx_v);
                self.asm.add_ri32(RBX, 8);
                self.asm.jmp(lbl_p1_vec);

                // Reduce 8 lanes of YMM_SS_ACC -> lane 0 of XMM_SS_ACC before scalar tail!
                self.asm.bind_label(lbl_p1_tail_entry);
                self.asm.hsum256_into_lane0(YMM_SS_ACC, SCRATCH0);

                self.asm.bind_label(lbl_p1_tail);
                self.asm.cmp_rr(RBX, R10);
                self.asm.jae(lbl_p2_entry);
                self.asm.lea_base_index1(R9, R8, RBX);
                self.emit_micro_ops(&pre_ops, false, true, R9, RBX);
                let rx_s = self.read_vreg(rms_in_vreg, SCRATCH0);
                self.asm.vfmadd231ss(YMM_SS_ACC, rx_s, rx_s);
                self.asm.add_ri32(RBX, 1);
                self.asm.jmp(lbl_p1_tail);

                // ---- Barrier: rstd = 1.0 / sqrt(ss * (1/cols) + eps) ----
                self.asm.bind_label(lbl_p2_entry);
                let inv_cols = 1.0f32 / (cols.max(1) as f32);
                self.asm.vbroadcastss_reg(YMM_SS_ACC, YMM_SS_ACC);
                self.asm.vbroadcastss_const(SCRATCH0, inv_cols.to_bits());
                self.asm.vbroadcastss_const(SCRATCH1, eps_bits);
                self.asm.vfmadd213ps(YMM_SS_ACC, SCRATCH0, SCRATCH1);
                self.asm.vsqrtps(YMM_SS_ACC, YMM_SS_ACC);
                self.asm.vbroadcastss_const(SCRATCH0, 1.0f32.to_bits());
                let rstd_dst = Self::dst_vreg(rstd_vreg, SCRATCH1);
                self.asm.vdivps(rstd_dst, SCRATCH0, YMM_SS_ACC);
                self.commit_vreg(rstd_vreg, rstd_dst);

                // ---- Pass 2: Pre-ops (no store) + Post-ops (with rstd) ----
                self.asm.xor_rr32(RBX);

                self.asm.bind_label(lbl_p2_vec);
                self.asm.lea_base_disp(RCX, RBX, 8);
                self.asm.cmp_rr(RCX, R10);
                self.asm.ja(lbl_p2_tail);
                self.asm.lea_base_index1(R9, R8, RBX);
                self.emit_micro_ops(&pre_ops, true, false, R9, RBX);
                self.emit_micro_ops(&post_ops, true, true, R9, RBX);
                self.asm.add_ri32(RBX, 8);
                self.asm.jmp(lbl_p2_vec);

                self.asm.bind_label(lbl_p2_tail);
                self.asm.cmp_rr(RBX, R10);
                self.asm.jae(lbl_row_next);
                self.asm.lea_base_index1(R9, R8, RBX);
                self.emit_micro_ops(&pre_ops, false, false, R9, RBX);
                self.emit_micro_ops(&post_ops, false, true, R9, RBX);
                self.asm.add_ri32(RBX, 1);
                self.asm.jmp(lbl_p2_tail);

                self.asm.bind_label(lbl_row_next);
                self.asm.add_rr(R8, R10);
                self.asm.add_ri32(R14, 1);
                self.asm.cmp_rr(R14, R15);
                self.asm.jb(lbl_row);
            }
        }

        // ---- Function Epilogue ----
        self.asm.bind_label(lbl_done);
        self.asm.vzeroupper();
        self.asm.lea_base_disp(RSP, RBP, -40);
        self.asm.pop_reg(R15);
        self.asm.pop_reg(R14);
        self.asm.pop_reg(R13);
        self.asm.pop_reg(R12);
        self.asm.pop_reg(RBX);
        self.asm.pop_reg(RBP);
        self.asm.ret();

        self.asm.finish()
    }
}

/// Emits position-independent `x86_64` AVX2+FMA machine code implementing `region`
/// under the [`synop_hal::CpuJitEntryFn`] C-ABI contract.
pub fn emit_x86_64_avx2_kernel(region: &FusedRegionIr) -> ComputeResult<Vec<u8>> {
    JitEmitter::new(region).emit_function()
}
