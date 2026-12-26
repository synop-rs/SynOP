use std::collections::HashMap;

use synop_compute::{ComputeError, ComputeResult};

// ============================================================================
// Low-Level x86_64 + AVX2 + FMA3 Machine Code Assembler (Zero External Crates)
// ============================================================================

/// Fast register-resident SSA virtual registers (`ymm0..ymm10`).
/// `ymm11` is reserved for Pass 1 `ss` row accumulator; `ymm12..ymm15` are scratch registers.
pub(super) const FAST_VREG_COUNT: usize = 11;
pub(super) const YMM_SS_ACC: u8 = 11;
pub(super) const SCRATCH0: u8 = 12;
pub(super) const SCRATCH1: u8 = 13;
pub(super) const SCRATCH2: u8 = 14;
pub(super) const SCRATCH3: u8 = 15;

/// Stack spill slot layout:
/// - `[rsp + 0..32]`  : dedicated scratch spill slot A (`SPILL_TMP_A`)
/// - `[rsp + 32..64]` : dedicated scratch spill slot B (`SPILL_TMP_B`)
/// - `[rsp + 64 + (vreg - 11)*32]` : spilled virtual registers (`vreg >= 11`)
pub(super) const SPILL_TMP_A: i32 = 0;
pub(super) const SPILL_TMP_B: i32 = 32;
pub(super) const VREG_SPILL_BASE: i32 = 64;

// GPR register IDs (System V AMD64)
pub(super) const RAX: u8 = 0;
pub(super) const RCX: u8 = 1;
pub(super) const RDX: u8 = 2;
pub(super) const RBX: u8 = 3;
pub(super) const RSP: u8 = 4;
pub(super) const RBP: u8 = 5;
pub(super) const RSI: u8 = 6;
pub(super) const RDI: u8 = 7;
pub(super) const R8: u8 = 8;
pub(super) const R9: u8 = 9;
pub(super) const R10: u8 = 10;
pub(super) const R12: u8 = 12;
pub(super) const R13: u8 = 13;
pub(super) const R14: u8 = 14;
pub(super) const R15: u8 = 15;

#[derive(Clone, Copy, Debug)]
pub(super) struct LabelId(usize);

pub(super) struct X86Asm {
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
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            labels: Vec::new(),
            branch_fixups: Vec::new(),
            const_pool: Vec::new(),
            const_map: HashMap::new(),
            const_fixups: Vec::new(),
        }
    }

    pub(super) fn new_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len());
        self.labels.push(None);
        id
    }

    pub(super) fn bind_label(&mut self, id: LabelId) {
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
    #[allow(clippy::too_many_arguments)]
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

    pub(super) fn push_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + (r & 7));
    }

    pub(super) fn pop_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + (r & 7));
    }

    pub(super) fn mov_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit_u8(0x89);
        self.emit_u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(super) fn mov_ri64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.emit_u8(0xB8 + (dst & 7));
        self.emit_u64(imm);
    }

    pub(super) fn xor_rr32(&mut self, r: u8) {
        self.rex(false, r, 0, r);
        self.emit_u8(0x31);
        self.emit_u8(0xC0 | ((r & 7) << 3) | (r & 7));
    }

    pub(super) fn add_rr(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit_u8(0x01);
        self.emit_u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(super) fn add_ri32(&mut self, dst: u8, imm: i32) {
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

    pub(super) fn sub_ri32(&mut self, dst: u8, imm: i32) {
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

    pub(super) fn and_ri8(&mut self, dst: u8, imm: i8) {
        self.rex(true, 0, 0, dst);
        self.emit_u8(0x83);
        self.emit_u8(0xE0 | (dst & 7));
        self.emit_u8(imm as u8);
    }

    pub(super) fn imul_rrr(&mut self, dst: u8, src: u8) {
        // dst = dst * src (64-bit)
        self.rex(true, dst, 0, src);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    pub(super) fn cmp_rr(&mut self, lhs: u8, rhs: u8) {
        // flags = lhs - rhs
        self.rex(true, rhs, 0, lhs);
        self.emit_u8(0x39);
        self.emit_u8(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }

    pub(super) fn lea_base_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.emit_u8(0x8D);
        self.emit_mem_base_disp(dst, base, disp);
    }

    pub(super) fn lea_base_index1(&mut self, dst: u8, base: u8, index: u8) {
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

    pub(super) fn mov_load_ptr(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.emit_u8(0x8B);
        self.emit_mem_base_disp(dst, base, disp);
    }

    pub(super) fn jmp(&mut self, target: LabelId) {
        self.emit_u8(0xE9);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned above (`>`).
    pub(super) fn ja(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x87);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned above-or-equal (`>=`).
    pub(super) fn jae(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x83);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    /// Jump if unsigned below (`<`).
    pub(super) fn jb(&mut self, target: LabelId) {
        self.emit_u8(0x0F);
        self.emit_u8(0x82);
        let patch = self.buf.len();
        self.emit_i32(0);
        let next = self.buf.len();
        self.branch_fixups.push((patch, next, target));
    }

    pub(super) fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub(super) fn vzeroupper(&mut self) {
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    // ---- AVX / AVX2 / FMA3 instructions ----

    pub(super) fn vmovups_load_idx4(&mut self, dst: u8, base: u8, idx: u8) {
        self.vex3(dst, idx, base, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x10);
        self.emit_mem_base_index4(dst, base, idx);
    }

    pub(super) fn vmovups_store_idx4(&mut self, base: u8, idx: u8, src: u8) {
        self.vex3(src, idx, base, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x11);
        self.emit_mem_base_index4(src, base, idx);
    }

    pub(super) fn vmovss_load_idx4(&mut self, dst: u8, base: u8, idx: u8) {
        self.vex3(dst, idx, base, 0x01, false, 0, false, 0x02);
        self.emit_u8(0x10);
        self.emit_mem_base_index4(dst, base, idx);
    }

    pub(super) fn vmovss_store_idx4(&mut self, base: u8, idx: u8, src: u8) {
        self.vex3(src, idx, base, 0x01, false, 0, false, 0x02);
        self.emit_u8(0x11);
        self.emit_mem_base_index4(src, base, idx);
    }

    pub(super) fn vmovaps_load_rsp(&mut self, dst: u8, disp: i32) {
        self.vex3(dst, 0, RSP, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x28);
        self.emit_mem_base_disp(dst, RSP, disp);
    }

    pub(super) fn vmovaps_store_rsp(&mut self, disp: i32, src: u8) {
        self.vex3(src, 0, RSP, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x29);
        self.emit_mem_base_disp(src, RSP, disp);
    }

    pub(super) fn vmovaps_rr(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x28);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    pub(super) fn vbroadcastss_const(&mut self, dst: u8, bits: u32) {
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

    pub(super) fn vbroadcastss_reg(&mut self, dst: u8, src_xmm: u8) {
        self.vex3(dst, 0, src_xmm, 0x02, false, 0, true, 0x01);
        self.emit_u8(0x18);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src_xmm & 7));
    }

    fn vps_bin(&mut self, opcode: u8, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x01, false, src1, true, 0x00);
        self.emit_u8(opcode);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    pub(super) fn vaddps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x58, dst, a, b);
    }
    pub(super) fn vsubps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5C, dst, a, b);
    }
    pub(super) fn vmulps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x59, dst, a, b);
    }
    pub(super) fn vdivps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5E, dst, a, b);
    }
    pub(super) fn vminps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5D, dst, a, b);
    }
    pub(super) fn vmaxps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x5F, dst, a, b);
    }
    pub(super) fn vandps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x54, dst, a, b);
    }
    pub(super) fn vxorps(&mut self, dst: u8, a: u8, b: u8) {
        self.vps_bin(0x57, dst, a, b);
    }

    pub(super) fn vsqrtps(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x00);
        self.emit_u8(0x51);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `dst = (a > b) ? 0xFFFFFFFF : 0x00000000` (quiet ordered GT, imm8 = 0x1E).
    pub(super) fn vcmpps_gt(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(dst, 0, b, 0x01, false, a, true, 0x00);
        self.emit_u8(0xC2);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (b & 7));
        self.emit_u8(0x1E);
    }

    /// `dst = src1 * dst + src2`
    pub(super) fn vfmadd213ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xA8);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `dst = src1 * src2 + dst`
    pub(super) fn vfmadd231ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xB8);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `dst = -(src1 * src2) + dst`
    pub(super) fn vfnmadd231ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, true, 0x01);
        self.emit_u8(0xBC);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// Scalar lane-0 FMA: `dst[0] = src1[0] * src2[0] + dst[0]`.
    pub(super) fn vfmadd231ss(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(dst, 0, src2, 0x02, false, src1, false, 0x01);
        self.emit_u8(0xB9);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    /// `vroundps ymm_dst, ymm_src, 0x08` (round to nearest-even, suppress inexact).
    pub(super) fn vroundps_nearest(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x03, false, 0, true, 0x01);
        self.emit_u8(0x08);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit_u8(0x08);
    }

    /// `vcvttps2dq ymm_dst, ymm_src` (float -> i32 truncation).
    pub(super) fn vcvttps2dq(&mut self, dst: u8, src: u8) {
        self.vex3(dst, 0, src, 0x01, false, 0, true, 0x02);
        self.emit_u8(0x5B);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    /// `vpaddd ymm_dst, ymm_a, ymm_b` (AVX2 8x i32 add).
    pub(super) fn vpaddd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex3(dst, 0, b, 0x01, false, a, true, 0x01);
        self.emit_u8(0xFE);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (b & 7));
    }

    /// `vpslld ymm_dst, ymm_src, imm8` (AVX2 8x i32 shift left logical).
    pub(super) fn vpslld_imm(&mut self, dst: u8, src: u8, imm8: u8) {
        // VEX.256.66.0F.WIG 72 /6 ib (dst in vvvv, src in rm!)
        self.vex3(0, 0, src, 0x01, false, dst, true, 0x01);
        self.emit_u8(0x72);
        self.emit_u8(0xC0 | (6 << 3) | (src & 7));
        self.emit_u8(imm8);
    }

    /// Horizontal sum of 8 f32 lanes in `acc` into lane 0 of `acc` (clobbers `tmp`).
    pub(super) fn hsum256_into_lane0(&mut self, acc: u8, tmp: u8) {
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
    pub(super) fn finish(mut self) -> ComputeResult<Vec<u8>> {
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
