//! Module `048`–`049`: Runtime ISA probe, MXCSR `DenormalGuard`, `.rodata` `SimdKernelVTable`,
//! explicit AVX2+FMA+F16C `std::arch` microkernels, BLIS 6×16 GEMM, and fused Q4_0/MXFP4 dot kernels.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, Ordering};
use synop_dtype::{F8E4M3FN, F8E8M0FNU, GgufQ4_0Block, Mxfp4Codec, ScalarCodec, BF16, F16};

/// Detected/active CPU SIMD instruction set tier (`1B`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuIsaLevel {
    Scalar = 0,
    Neon = 1,
    SveVla = 2,
    RvvVla = 3,
    Avx2Fma = 4,
    Avx512F = 5,
    Avx512Bf16Vnni = 6,
}

impl CpuIsaLevel {
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::SveVla => "sve_vla",
            Self::RvvVla => "rvv_vla",
            Self::Avx2Fma => "avx2_fma",
            Self::Avx512F => "avx512f",
            Self::Avx512Bf16Vnni => "avx512_bf16_vnni",
        }
    }

    pub fn parse_env_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Self::Scalar),
            "neon" => Some(Self::Neon),
            "sve" | "sve_vla" => Some(Self::SveVla),
            "rvv" | "rvv_vla" => Some(Self::RvvVla),
            "avx2" | "avx2_fma" => Some(Self::Avx2Fma),
            "avx512" | "avx512f" => Some(Self::Avx512F),
            "avx512_bf16" | "avx512_bf16_vnni" => Some(Self::Avx512Bf16Vnni),
            _ => None,
        }
    }

    pub const fn static_f32_lanes(self) -> Option<usize> {
        match self {
            Self::Scalar => Some(1),
            Self::Neon => Some(4),
            Self::Avx2Fma => Some(8),
            Self::Avx512F | Self::Avx512Bf16Vnni => Some(16),
            Self::SveVla | Self::RvvVla => None,
        }
    }

    pub const fn can_downgrade_from(self, detected: Self) -> bool {
        (self as u8) <= (detected as u8)
    }
}

/// Runtime CPU ISA capability probe with downgrade-only `SYNOP_CPU_ISA` override.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsaCapabilityProbe {
    pub detected_isa: CpuIsaLevel,
    pub active_isa: CpuIsaLevel,
    pub runtime_vlen_bytes: u16,
    pub env_override_applied: bool,
    pub env_override_rejected_upgrade: bool,
    pub has_bf16_hw: bool,
    pub has_vnni_or_i8mm: bool,
    pub has_f16c_or_fp16: bool,
    pub has_amx_tile: bool,
}

impl IsaCapabilityProbe {
    pub const ENV_VAR_ISA: &'static str = "SYNOP_CPU_ISA";

    pub fn probe() -> Self {
        #[cfg(target_arch = "x86_64")]
        let (detected, has_f16c, has_bf16, has_vnni) = {
            let has_f16c = std::arch::is_x86_feature_detected!("f16c");
            let has_bf16 = std::arch::is_x86_feature_detected!("avx512bf16");
            let has_vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            let detected = if std::arch::is_x86_feature_detected!("avx512f") {
                if has_bf16 && has_vnni {
                    CpuIsaLevel::Avx512Bf16Vnni
                } else {
                    CpuIsaLevel::Avx512F
                }
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                CpuIsaLevel::Avx2Fma
            } else {
                CpuIsaLevel::Scalar
            };
            (detected, has_f16c, has_bf16, has_vnni)
        };
        #[cfg(target_arch = "aarch64")]
        let (detected, has_f16c, has_bf16, has_vnni) = (CpuIsaLevel::Neon, false, false, false);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (detected, has_f16c, has_bf16, has_vnni) = (CpuIsaLevel::Scalar, false, false, false);

        let req = std::env::var(Self::ENV_VAR_ISA)
            .ok()
            .and_then(|s| CpuIsaLevel::parse_env_name(&s));
        let (active_isa, env_override_applied, env_override_rejected_upgrade) = match req {
            Some(r) if r.can_downgrade_from(detected) => (r, true, false),
            Some(_) => (detected, false, true),
            None => (detected, false, false),
        };
        let vlen_bytes = match active_isa {
            CpuIsaLevel::Avx512F | CpuIsaLevel::Avx512Bf16Vnni => 64,
            CpuIsaLevel::Avx2Fma => 32,
            CpuIsaLevel::Neon => 16,
            _ => 4,
        };

        Self {
            detected_isa: detected,
            active_isa,
            runtime_vlen_bytes: vlen_bytes,
            env_override_applied,
            env_override_rejected_upgrade,
            has_bf16_hw: has_bf16,
            has_vnni_or_i8mm: has_vnni,
            has_f16c_or_fp16: has_f16c,
            has_amx_tile: false,
        }
    }

    pub const fn f32_lanes(&self) -> usize {
        (self.runtime_vlen_bytes as usize) / 4
    }
}

/// Masked tail padding policy for SIMD vector reductions & singular unary ops.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskedTailPolicy {
    ZeroPad = 0,
    OnePadSingular = 1,
    NegInfPadMax = 2,
    PosInfPadMin = 3,
}

impl MaskedTailPolicy {
    pub const ACCUM_SLOT_ALIGN_BYTES: usize = 128;
    pub const TREE_REDUCE_WAYS: usize = 4;

    pub const fn pad_value_f32(self) -> f32 {
        match self {
            Self::ZeroPad => 0.0,
            Self::OnePadSingular => 1.0,
            Self::NegInfPadMax => f32::NEG_INFINITY,
            Self::PosInfPadMin => f32::INFINITY,
        }
    }
}

pub use synop_opschema::DenormalMode;

/// RAII `!Send + !Sync` guard saving and restoring x86_64 MXCSR (FTZ + DAZ) across kernel scope.
pub struct DenormalGuard {
    saved_state: u64,
    applied_mode: DenormalMode,
    modified: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl DenormalGuard {
    pub const X86_MXCSR_FTZ: u32 = 1 << 15;
    pub const X86_MXCSR_DAZ: u32 = 1 << 6;

    pub fn enter(mode: DenormalMode) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let mut old: u32 = 0;
            // SAFETY: SSE `stmxcsr` is baseline on x86_64.
            unsafe {
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut old, options(nostack, preserves_flags));
            }
            let target = match mode {
                DenormalMode::Preserve => old & !(Self::X86_MXCSR_FTZ | Self::X86_MXCSR_DAZ),
                DenormalMode::FlushToZero => old | Self::X86_MXCSR_FTZ | Self::X86_MXCSR_DAZ,
            };
            let modified = target != old;
            if modified {
                // SAFETY: SSE `ldmxcsr` is baseline on x86_64; only FTZ/DAZ bits toggled.
                unsafe {
                    core::arch::asm!("ldmxcsr [{}]", in(reg) &target, options(nostack, preserves_flags));
                }
            }
            Self {
                saved_state: old as u64,
                applied_mode: mode,
                modified,
                _not_send_sync: PhantomData,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                saved_state: 0,
                applied_mode: mode,
                modified: false,
                _not_send_sync: PhantomData,
            }
        }
    }

    pub const fn saved_register_bits(&self) -> u64 {
        self.saved_state
    }

    pub const fn applied_mode(&self) -> DenormalMode {
        self.applied_mode
    }

    pub const fn was_modified(&self) -> bool {
        self.modified
    }
}

impl Drop for DenormalGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if self.modified {
            let saved = self.saved_state as u32;
            // SAFETY: restoring exact saved MXCSR state.
            unsafe {
                core::arch::asm!("ldmxcsr [{}]", in(reg) &saved, options(nostack, preserves_flags));
            }
        }
    }
}

// ============================================================================
// SimdKernelVTable (Write-once .rodata dispatch, lock-free Relaxed load)
// ============================================================================

#[repr(C)]
pub struct SimdKernelVTable {
    pub isa: CpuIsaLevel,
    pub preferred_mr: u16,
    pub preferred_nr: u16,
    pub vlen_f32_hint: u16,
    pub f16_to_f32_slice: unsafe fn(*const u16, *mut f32, usize),
    pub f32_to_f16_slice: unsafe fn(*const f32, *mut u16, usize),
    pub bf16_to_f32_slice: unsafe fn(*const u16, *mut f32, usize),
    pub f32_to_bf16_slice: unsafe fn(*const f32, *mut u16, usize),
    pub fp8_e4m3fn_decode_f32: unsafe fn(*const u8, *mut f32, usize),
    pub dot_f32: unsafe fn(*const f32, *const f32, usize) -> f32,
    pub axpy_f32: unsafe fn(f32, *const f32, *mut f32, usize),
    /// BLIS register-tiled GEMM microkernel: `C[mr x nr] = alpha * A_pack[kc x mr]^T * B_pack[kc x nr] + beta * C`.
    pub gemm_ukernel_f32: unsafe fn(usize, f32, *const f32, *const f32, f32, *mut f32, usize),
    /// Fused quantized Q4_0 dot product over `n_blocks` contiguous 18-byte blocks.
    pub dot_q4_0_f32: unsafe fn(*const u8, *const f32, usize) -> f32,
    /// Fused quantized MXFP4 dot product over `n_blocks` blocks (16B data + 1B E8M0 each).
    pub dot_mxfp4_f32: unsafe fn(*const u8, *const u8, *const f32, usize) -> f32,
    /// Numerically stable in-place row softmax over `len` elements; returns `lse = max + ln(sum)`.
    pub softmax_row_f32: unsafe fn(*mut f32, usize) -> f32,
}

static GLOBAL_VTABLE: AtomicPtr<SimdKernelVTable> = AtomicPtr::new(core::ptr::null_mut());

impl SimdKernelVTable {
    pub fn init_once(probe: &IsaCapabilityProbe) -> &'static Self {
        let vt = Self::for_isa(probe.active_isa, probe.has_f16c_or_fp16);
        GLOBAL_VTABLE.store(vt as *const Self as *mut Self, Ordering::Release);
        vt
    }

    #[inline]
    pub fn global() -> &'static Self {
        let p = GLOBAL_VTABLE.load(Ordering::Relaxed);
        if !p.is_null() {
            // SAFETY: only ever populated with `&'static SimdKernelVTable` in `.rodata`.
            return unsafe { &*p };
        }
        let probe = IsaCapabilityProbe::probe();
        Self::init_once(&probe)
    }

    pub fn for_isa(isa: CpuIsaLevel, has_f16c: bool) -> &'static Self {
        #[cfg(target_arch = "x86_64")]
        {
            if matches!(isa, CpuIsaLevel::Avx512F | CpuIsaLevel::Avx512Bf16Vnni) {
                return if has_f16c {
                    &Avx512FBackend::VTABLE_F16C
                } else {
                    &Avx512FBackend::VTABLE
                };
            }
            if matches!(isa, CpuIsaLevel::Avx2Fma) {
                return if has_f16c {
                    &Avx2FmaBackend::VTABLE_F16C
                } else {
                    &Avx2FmaBackend::VTABLE
                };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if matches!(isa, CpuIsaLevel::Neon | CpuIsaLevel::SveVla) {
                let _ = has_f16c;
                return &NeonBackend::VTABLE;
            }
        }
        let _ = (isa, has_f16c);
        &ScalarIsaBackend::VTABLE
    }
}

// ============================================================================
// Scalar Fallback Oracle Backend (MR=4, NR=4)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct ScalarIsaBackend;

impl ScalarIsaBackend {
    pub const VTABLE: SimdKernelVTable = SimdKernelVTable {
        isa: CpuIsaLevel::Scalar,
        preferred_mr: 4,
        preferred_nr: 4,
        vlen_f32_hint: 1,
        f16_to_f32_slice: scalar_f16_to_f32,
        f32_to_f16_slice: scalar_f32_to_f16,
        bf16_to_f32_slice: scalar_bf16_to_f32,
        f32_to_bf16_slice: scalar_f32_to_bf16,
        fp8_e4m3fn_decode_f32: scalar_fp8_e4m3fn_decode,
        dot_f32: scalar_dot_f32,
        axpy_f32: scalar_axpy_f32,
        gemm_ukernel_f32: scalar_gemm_ukernel_4x4,
        dot_q4_0_f32: scalar_dot_q4_0_f32,
        dot_mxfp4_f32: scalar_dot_mxfp4_f32,
        softmax_row_f32: scalar_softmax_row_f32,
    };
}

unsafe fn scalar_f16_to_f32(src: *const u16, dst: *mut f32, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees `src` and `dst` are valid for `len` elements and non-overlapping.
        unsafe { *dst.add(i) = F16::from_bits(*src.add(i)).to_f32_const() };
    }
}

unsafe fn scalar_f32_to_f16(src: *const f32, dst: *mut u16, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees `src` and `dst` are valid for `len` elements and non-overlapping.
        unsafe { *dst.add(i) = F16::from_f32_const(*src.add(i)).to_bits() };
    }
}

unsafe fn scalar_bf16_to_f32(src: *const u16, dst: *mut f32, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees `src` and `dst` are valid for `len` elements and non-overlapping.
        unsafe { *dst.add(i) = BF16::from_bits(*src.add(i)).to_f32_const() };
    }
}

unsafe fn scalar_f32_to_bf16(src: *const f32, dst: *mut u16, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees `src` and `dst` are valid for `len` elements and non-overlapping.
        unsafe { *dst.add(i) = BF16::from_f32_const(*src.add(i)).to_bits() };
    }
}

unsafe fn scalar_fp8_e4m3fn_decode(src: *const u8, dst: *mut f32, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees `src` and `dst` are valid for `len` elements and non-overlapping.
        unsafe { *dst.add(i) = F8E4M3FN::from_bits(*src.add(i)).to_f32() };
    }
}

unsafe fn scalar_dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = len / 4;
    for c in 0..chunks {
        let i = c * 4;
        // SAFETY: `i + 3 < chunks * 4 <= len`, and caller guarantees `a`/`b` are valid for `len` f32s.
        unsafe {
            s0 += *a.add(i) * *b.add(i);
            s1 += *a.add(i + 1) * *b.add(i + 1);
            s2 += *a.add(i + 2) * *b.add(i + 2);
            s3 += *a.add(i + 3) * *b.add(i + 3);
        }
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..len {
        // SAFETY: `i < len`, and caller guarantees `a`/`b` are valid for `len` f32s.
        unsafe { acc += *a.add(i) * *b.add(i) };
    }
    acc
}

unsafe fn scalar_axpy_f32(alpha: f32, x: *const f32, y: *mut f32, len: usize) {
    for i in 0..len {
        // SAFETY: `i < len`, and caller guarantees `x`/`y` are valid for `len` f32s.
        unsafe { *y.add(i) += alpha * *x.add(i) };
    }
}

unsafe fn scalar_gemm_ukernel_4x4(
    kc: usize,
    alpha: f32,
    ap: *const f32,
    bp: *const f32,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    let mut acc = [[0.0f32; 4]; 4];
    for p in 0..kc {
        // SAFETY: caller guarantees packed panels `ap` and `bp` contain `kc * 4` valid f32s.
        unsafe {
            let a0 = *ap.add(p * 4);
            let a1 = *ap.add(p * 4 + 1);
            let a2 = *ap.add(p * 4 + 2);
            let a3 = *ap.add(p * 4 + 3);
            let b0 = *bp.add(p * 4);
            let b1 = *bp.add(p * 4 + 1);
            let b2 = *bp.add(p * 4 + 2);
            let b3 = *bp.add(p * 4 + 3);
            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[0][2] += a0 * b2;
            acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
            acc[1][2] += a1 * b2;
            acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0;
            acc[2][1] += a2 * b1;
            acc[2][2] += a2 * b2;
            acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0;
            acc[3][1] += a3 * b1;
            acc[3][2] += a3 * b2;
            acc[3][3] += a3 * b3;
        }
    }
    for r in 0..4 {
        for col in 0..4 {
            // SAFETY: caller guarantees `c` has 4 rows with stride `ldc >= 4` of valid writable f32s.
            unsafe {
                let ptr = c.add(r * ldc + col);
                *ptr = if beta == 0.0 {
                    alpha * acc[r][col]
                } else {
                    alpha * acc[r][col] + beta * *ptr
                };
            }
        }
    }
}

unsafe fn scalar_dot_q4_0_f32(blocks: *const u8, rhs: *const f32, n_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        // SAFETY: caller guarantees `blocks` has `n_blocks * 18` readable bytes and `rhs` has `n_blocks * 32` aligned readable f32s.
        unsafe {
            let arr: [u8; 18] = core::ptr::read_unaligned(blocks.add(b * 18) as *const [u8; 18]);
            let blk = GgufQ4_0Block::from_raw(arr);
            let r_arr: &[f32; 32] = &*(rhs.add(b * 32) as *const [f32; 32]);
            acc += blk.dot_f32_array(r_arr);
        }
    }
    acc
}

unsafe fn scalar_dot_mxfp4_f32(
    q_data: *const u8,
    scales: *const u8,
    rhs: *const f32,
    n_blocks: usize,
) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        // SAFETY: caller guarantees `q_data` (`n_blocks * 16` bytes), `scales` (`n_blocks` bytes), and `rhs` (`n_blocks * 32` f32s) are valid.
        unsafe {
            let d: &[u8; 16] = &*(q_data.add(b * 16) as *const [u8; 16]);
            let s = F8E8M0FNU::from_bits(*scales.add(b));
            let r: &[f32; 32] = &*(rhs.add(b * 32) as *const [f32; 32]);
            acc += Mxfp4Codec::dot_f32_block(d, s, r);
        }
    }
    acc
}

/// Fast branchless degree-5 minimax `exp(x)` for `x <= 0.0` (max rel error < 2e-7).
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    if x <= -87.33654f32 {
        return 0.0f32;
    }
    const LOG2E: f32 = 1.4426950408889634f32;
    const LN2_HI: f32 = 0.693145751953125f32;
    const LN2_LO: f32 = 1.428606765330187e-6f32;
    let t = x * LOG2E;
    let k = t.round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0f32
        + r * (1.0f32
            + r * (0.5f32
                + r * (0.16666667f32 + r * (0.041666668f32 + r * 0.008333334f32))));
    let pow2k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    p * pow2k
}

/// Portable auto-vectorizable row softmax (4-wide unrolled minimax exp).
unsafe fn scalar_softmax_row_f32(row: *mut f32, len: usize) -> f32 {
    if len == 0 {
        return f32::NEG_INFINITY;
    }
    // SAFETY: caller guarantees `row` is valid for `len` mutable f32s.
    let slice = unsafe { core::slice::from_raw_parts_mut(row, len) };
    let mut m0 = f32::NEG_INFINITY;
    let mut m1 = f32::NEG_INFINITY;
    let mut m2 = f32::NEG_INFINITY;
    let mut m3 = f32::NEG_INFINITY;
    let chunks = len / 4;
    for c in 0..chunks {
        let i = c * 4;
        if slice[i] > m0 { m0 = slice[i]; }
        if slice[i + 1] > m1 { m1 = slice[i + 1]; }
        if slice[i + 2] > m2 { m2 = slice[i + 2]; }
        if slice[i + 3] > m3 { m3 = slice[i + 3]; }
    }
    let mut max_v = m0.max(m1).max(m2.max(m3));
    for &v in &slice[chunks * 4..] {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        slice.fill(0.0);
        return f32::NEG_INFINITY;
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for c in 0..chunks {
        let i = c * 4;
        let e0 = fast_exp_neg_f32(slice[i] - max_v);
        let e1 = fast_exp_neg_f32(slice[i + 1] - max_v);
        let e2 = fast_exp_neg_f32(slice[i + 2] - max_v);
        let e3 = fast_exp_neg_f32(slice[i + 3] - max_v);
        slice[i] = e0;
        slice[i + 1] = e1;
        slice[i + 2] = e2;
        slice[i + 3] = e3;
        s0 += e0;
        s1 += e1;
        s2 += e2;
        s3 += e3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for v in &mut slice[chunks * 4..] {
        let e = fast_exp_neg_f32(*v - max_v);
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0f32 / sum;
        for v in slice.iter_mut() {
            *v *= inv;
        }
        max_v + sum.ln()
    } else {
        slice.fill(0.0);
        f32::NEG_INFINITY
    }
}
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Avx2FmaBackend;

#[cfg(target_arch = "x86_64")]
impl Avx2FmaBackend {
    pub const VTABLE: SimdKernelVTable = SimdKernelVTable {
        isa: CpuIsaLevel::Avx2Fma,
        preferred_mr: 6,
        preferred_nr: 16,
        vlen_f32_hint: 8,
        f16_to_f32_slice: scalar_f16_to_f32,
        f32_to_f16_slice: scalar_f32_to_f16,
        bf16_to_f32_slice: avx2_bf16_to_f32,
        f32_to_bf16_slice: avx2_f32_to_bf16_rne,
        fp8_e4m3fn_decode_f32: avx2_fp8_e4m3fn_decode,
        dot_f32: avx2_dot_f32,
        axpy_f32: avx2_axpy_f32,
        gemm_ukernel_f32: avx2_gemm_ukernel_6x16,
        dot_q4_0_f32: avx2_dot_q4_0_f32,
        dot_mxfp4_f32: avx2_dot_mxfp4_f32,
        softmax_row_f32: avx2_softmax_row_f32,
    };

    pub const VTABLE_F16C: SimdKernelVTable = SimdKernelVTable {
        f16_to_f32_slice: avx2_f16c_f16_to_f32,
        f32_to_f16_slice: avx2_f16c_f32_to_f16,
        ..Self::VTABLE
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2_f16c_f16_to_f32(src: *const u16, dst: *mut f32, len: usize) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2+F16C enabled via `#[target_feature]`, unaligned loads/stores within caller bounds.
        unsafe {
            let v16 = _mm_loadu_si128(src.add(i) as *const __m128i);
            let vf32 = _mm256_cvtph_ps(v16);
            _mm256_storeu_ps(dst.add(i), vf32);
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `src`/`dst` bounds.
        unsafe { *dst.add(i) = F16::from_bits(*src.add(i)).to_f32_const() };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2_f16c_f32_to_f16(src: *const f32, dst: *mut u16, len: usize) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2+F16C enabled via `#[target_feature]`, unaligned loads/stores within caller bounds.
        unsafe {
            let vf32 = _mm256_loadu_ps(src.add(i));
            // _MM_FROUND_TO_NEAREST_INT = 0x00 (exact IEEE-754 RNE)
            let v16 = _mm256_cvtps_ph(vf32, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, v16);
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `src`/`dst` bounds.
        unsafe { *dst.add(i) = F16::from_f32_const(*src.add(i)).to_bits() };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_bf16_to_f32(src: *const u16, dst: *mut f32, len: usize) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2 enabled via `#[target_feature]`, unaligned loads/stores within caller bounds.
        unsafe {
            let v16 = _mm_loadu_si128(src.add(i) as *const __m128i);
            let v32 = _mm256_cvtepu16_epi32(v16);
            let shifted = _mm256_slli_epi32(v32, 16);
            _mm256_storeu_ps(dst.add(i), _mm256_castsi256_ps(shifted));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `src`/`dst` bounds.
        unsafe { *dst.add(i) = BF16::from_bits(*src.add(i)).to_f32_const() };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_f32_to_bf16_rne(src: *const f32, dst: *mut u16, len: usize) {
    use core::arch::x86_64::*;
    let bias_base = _mm256_set1_epi32(0x0000_7FFF);
    let one = _mm256_set1_epi32(1);
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
    let inf_bits = _mm256_set1_epi32(0x7F80_0000);
    let qnan_bf16 = _mm256_set1_epi32(0x7FC0);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2 enabled via `#[target_feature]`, unaligned loads/stores within caller bounds.
        unsafe {
            let bits = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
            let bias = _mm256_add_epi32(bias_base, lsb);
            let rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
            let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, abs_mask), inf_bits);
            let res32 = _mm256_blendv_epi8(rounded, qnan_bf16, is_nan);
            // Pack low 16 bits of each 32-bit lane across two 128-bit halves.
            let lo = _mm256_castsi256_si128(res32);
            let hi = _mm256_extracti128_si256(res32, 1);
            let packed = _mm_packus_epi32(lo, hi);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, packed);
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `src`/`dst` bounds.
        unsafe { *dst.add(i) = BF16::from_f32_const(*src.add(i)).to_bits() };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fp8_e4m3fn_decode(src: *const u8, dst: *mut f32, len: usize) {
    use core::arch::x86_64::*;
    let lut_ptr = F8E4M3FN::DECODE_LUT.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, `idx` lanes are in `0..256` indexing 256-entry `DECODE_LUT`, AVX2 enabled.
        unsafe {
            // Load 8 bytes -> zero-extend to 8x i32 indices -> AVX2 vgatherdps from 1 KiB L1 LUT!
            let raw64 = core::ptr::read_unaligned(src.add(i) as *const u64);
            let v8 = _mm_cvtsi64_si128(raw64 as i64);
            let idx = _mm256_cvtepu8_epi32(v8);
            let vals = _mm256_i32gather_ps(lut_ptr, idx, 4);
            _mm256_storeu_ps(dst.add(i), vals);
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `src`/`dst` bounds.
        unsafe { *dst.add(i) = F8E4M3FN::DECODE_LUT[*src.add(i) as usize] };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, AVX2+FMA enabled via `#[target_feature]`, unaligned loads within caller bounds.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
                acc3,
            );
        }
        i += 32;
    }
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2+FMA enabled via `#[target_feature]`, unaligned loads within caller bounds.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        }
        i += 8;
    }
    let sum_vec = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // SAFETY: AVX2+FMA is active on this function via `#[target_feature]`.
    let mut sum = unsafe { hsum256_ps(sum_vec) };
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `a`/`b` bounds.
        unsafe { sum += *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_axpy_f32(alpha: f32, x: *const f32, y: *mut f32, len: usize) {
    use core::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, AVX2+FMA enabled via `#[target_feature]`, unaligned loads/stores within caller bounds.
        unsafe {
            let vx = _mm256_loadu_ps(x.add(i));
            let vy = _mm256_loadu_ps(y.add(i));
            _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vx, vy));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`, within caller-guaranteed `x`/`y` bounds.
        unsafe { *y.add(i) += alpha * *x.add(i) };
        i += 1;
    }
}

/// Classic BLIS 6×16 AVX2+FMA GEMM microkernel (12 YMM accumulators, 16 FLOPs/cycle peak).
///
/// `ap` is packed row-major `[kc][6]` (6 elements per `k` step).
/// `bp` is packed row-major `[kc][16]` (16 elements per `k` step).
/// `c` is row-major `[6][ldc]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_gemm_ukernel_6x16(
    kc: usize,
    alpha: f32,
    ap: *const f32,
    bp: *const f32,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use core::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();

    let mut p = 0usize;
    while p + 4 <= kc {
        // SAFETY: caller guarantees packed panels `ap` (`kc * 6` f32s) and `bp` (`kc * 16` f32s) are valid.
        unsafe {
            _mm_prefetch(bp.add((p + 8) * 16) as *const i8, _MM_HINT_T0);
            _mm_prefetch(ap.add((p + 8) * 6) as *const i8, _MM_HINT_T0);
            for u in 0..4 {
                let bp_row = bp.add((p + u) * 16);
                let b0 = _mm256_loadu_ps(bp_row);
                let b1 = _mm256_loadu_ps(bp_row.add(8));
                let ap_row = ap.add((p + u) * 6);

                let a0 = _mm256_broadcast_ss(&*ap_row);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);

                let a1 = _mm256_broadcast_ss(&*ap_row.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);

                let a2 = _mm256_broadcast_ss(&*ap_row.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);

                let a3 = _mm256_broadcast_ss(&*ap_row.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);

                let a4 = _mm256_broadcast_ss(&*ap_row.add(4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);

                let a5 = _mm256_broadcast_ss(&*ap_row.add(5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);
            }
        }
        p += 4;
    }
    while p < kc {
        // SAFETY: caller guarantees packed panels `ap` (`kc * 6` f32s) and `bp` (`kc * 16` f32s) are valid.
        unsafe {
            let bp_row = bp.add(p * 16);
            let b0 = _mm256_loadu_ps(bp_row);
            let b1 = _mm256_loadu_ps(bp_row.add(8));
            let ap_row = ap.add(p * 6);

            let a0 = _mm256_broadcast_ss(&*ap_row);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*ap_row.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*ap_row.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*ap_row.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*ap_row.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*ap_row.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }
        p += 1;
    }

    let va = _mm256_set1_ps(alpha);
    let vb = _mm256_set1_ps(beta);
    let rows = [
        (c00, c01),
        (c10, c11),
        (c20, c21),
        (c30, c31),
        (c40, c41),
        (c50, c51),
    ];
    if beta == 0.0 {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            // SAFETY: caller guarantees `c` has 6 rows with stride `ldc >= 16` writable f32s.
            unsafe {
                let row_ptr = c.add(r * ldc);
                _mm256_storeu_ps(row_ptr, _mm256_mul_ps(va, v0));
                _mm256_storeu_ps(row_ptr.add(8), _mm256_mul_ps(va, v1));
            }
        }
    } else {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            // SAFETY: caller guarantees `c` has 6 rows with stride `ldc >= 16` readable/writable f32s.
            unsafe {
                let row_ptr = c.add(r * ldc);
                let old0 = _mm256_loadu_ps(row_ptr);
                let old1 = _mm256_loadu_ps(row_ptr.add(8));
                _mm256_storeu_ps(row_ptr, _mm256_fmadd_ps(va, v0, _mm256_mul_ps(vb, old0)));
                _mm256_storeu_ps(
                    row_ptr.add(8),
                    _mm256_fmadd_ps(va, v1, _mm256_mul_ps(vb, old1)),
                );
            }
        }
    }
}

/// Explicit AVX2+FMA fused GGUF Q4_0 dot product (`32` elements per 18B block -> 4 YMM FMAs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_q4_0_f32(blocks: *const u8, rhs: *const f32, n_blocks: usize) -> f32 {
    use core::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let mut total = _mm256_setzero_ps();

    for b in 0..n_blocks {
        // SAFETY: caller guarantees `blocks` has `n_blocks * 18` bytes and `rhs` has `n_blocks * 32` f32s.
        unsafe {
            let bp = blocks.add(b * 18);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let d = _mm256_set1_ps(F16::from_bits(d_bits).to_f32_const());
            let packed = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
            let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

            let rp = rhs.add(b * 32);
            let p0 = _mm256_mul_ps(q0, _mm256_loadu_ps(rp));
            let p1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(rp.add(8)), p0);
            let p2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(rp.add(16)), p1);
            let p3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(rp.add(24)), p2);
            total = _mm256_fmadd_ps(d, p3, total);
        }
    }
    // SAFETY: AVX2+FMA is active on this function via `#[target_feature]`.
    unsafe { hsum256_ps(total) }
}

/// Explicit AVX2+FMA fused OCP MXFP4 (`E2M1` + `E8M0`) dot product (32 elements/block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_mxfp4_f32(
    q_data: *const u8,
    scales: *const u8,
    rhs: *const f32,
    n_blocks: usize,
) -> f32 {
    use core::arch::x86_64::*;
    // Positive magnitude LUT (indices 0..8) in 256-bit YMM register -> zero memory traffic!
    // Sign bit (bit 3 of nibble) is applied via bit-XOR into IEEE-754 sign bit!
    let pos_lut = _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    let mask_mag = _mm256_set1_epi32(0x07);
    let mask_sgn = _mm256_set1_epi32(0x08);
    let mut total = _mm256_setzero_ps();

    #[inline(always)]
    unsafe fn decode_8_nibbles(
        nibs_i32: __m256i,
        pos_lut: __m256,
        mask_mag: __m256i,
        mask_sgn: __m256i,
    ) -> __m256 {
        let mag_idx = _mm256_and_si256(nibs_i32, mask_mag);
        let mag = _mm256_permutevar8x32_ps(pos_lut, mag_idx);
        let sgn_bit = _mm256_slli_epi32(_mm256_and_si256(nibs_i32, mask_sgn), 28);
        _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn_bit))
    }

    for b in 0..n_blocks {
        // SAFETY: caller guarantees `q_data` (`n_blocks * 16` bytes), `scales` (`n_blocks` bytes), and `rhs` (`n_blocks * 32` f32s) are valid.
        unsafe {
            let s_raw = *scales.add(b);
            if s_raw == 0xFF {
                return f32::NAN;
            }
            let sf = _mm256_set1_ps(F8E8M0FNU::from_bits(s_raw).to_f32_pow2());
            let qp = q_data.add(b * 16);
            let rp = rhs.add(b * 32);

            // Process 4 groups of 4 bytes (= 8 interleaved nibbles each)
            let mut blk_acc = _mm256_setzero_ps();
            for g in 0..4 {
                let bytes4 = core::ptr::read_unaligned(qp.add(g * 4) as *const u32);
                // Unpack 4 bytes -> 8 consecutive nibbles [b0_lo, b0_hi, b1_lo, b1_hi, ...]
                let nibs = _mm256_setr_epi32(
                    (bytes4 & 0x0F) as i32,
                    ((bytes4 >> 4) & 0x0F) as i32,
                    ((bytes4 >> 8) & 0x0F) as i32,
                    ((bytes4 >> 12) & 0x0F) as i32,
                    ((bytes4 >> 16) & 0x0F) as i32,
                    ((bytes4 >> 20) & 0x0F) as i32,
                    ((bytes4 >> 24) & 0x0F) as i32,
                    ((bytes4 >> 28) & 0x0F) as i32,
                );
                let qv = decode_8_nibbles(nibs, pos_lut, mask_mag, mask_sgn);
                let rv = _mm256_loadu_ps(rp.add(g * 8));
                blk_acc = _mm256_fmadd_ps(qv, rv, blk_acc);
            }
            total = _mm256_fmadd_ps(sf, blk_acc, total);
        }
    }
    // SAFETY: AVX2+FMA is active on this function via `#[target_feature]`.
    unsafe { hsum256_ps(total) }
}

/// Explicit x86_64 AVX2+FMA 8-wide in-place row softmax (degree-5 minimax exp, <2e-7 rel err).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_softmax_row_f32(row: *mut f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    if len == 0 {
        return f32::NEG_INFINITY;
    }
    // 1. Vectorized max
    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`, within caller-guaranteed bounds.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(row.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(row.add(i + 8)));
        }
        i += 16;
    }
    vmax0 = _mm256_max_ps(vmax0, vmax1);
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, within caller-guaranteed bounds.
        unsafe {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(row.add(i)));
        }
        i += 8;
    }
    // Horizontal max of 8 lanes
    let hi128 = _mm256_extractf128_ps(vmax0, 1);
    let lo128 = _mm256_castps256_ps128(vmax0);
    let m128 = _mm_max_ps(lo128, hi128);
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    let mut max_v = _mm_cvtss_f32(m32);
    while i < len {
        // SAFETY: `i < len`.
        let v = unsafe { *row.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    if !max_v.is_finite() {
        // SAFETY: caller guarantees `row` is valid for `len` mutable f32s.
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }

    // 2. Vectorized exp(x - max_v) + sum
    let v_max = _mm256_set1_ps(max_v);
    let v_min_x = _mm256_set1_ps(-87.33654f32);
    let v_log2e = _mm256_set1_ps(1.4426950408889634f32);
    let v_ln2_hi = _mm256_set1_ps(0.693145751953125f32);
    let v_ln2_lo = _mm256_set1_ps(1.428606765330187e-6f32);
    let v_c5 = _mm256_set1_ps(0.008333334f32);
    let v_c4 = _mm256_set1_ps(0.041666668f32);
    let v_c3 = _mm256_set1_ps(0.16666667f32);
    let v_c2 = _mm256_set1_ps(0.5f32);
    let v_one = _mm256_set1_ps(1.0f32);
    let v_127 = _mm256_set1_epi32(127);

    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= len {
        // SAFETY: `j + 8 <= len`, AVX2+FMA enabled via `#[target_feature]`.
        unsafe {
            let x = _mm256_sub_ps(_mm256_loadu_ps(row.add(j)), v_max);
            let xc = _mm256_max_ps(x, v_min_x);
            let k = _mm256_round_ps(_mm256_mul_ps(xc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let r = _mm256_fnmadd_ps(k, v_ln2_lo, _mm256_fnmadd_ps(k, v_ln2_hi, xc));
            let p = _mm256_fmadd_ps(r, v_c5, v_c4);
            let p = _mm256_fmadd_ps(r, p, v_c3);
            let p = _mm256_fmadd_ps(r, p, v_c2);
            let p = _mm256_fmadd_ps(r, p, v_one);
            let p = _mm256_fmadd_ps(r, p, v_one);
            let ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), v_127);
            let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
            let mask_ok = _mm256_cmp_ps(x, v_min_x, _CMP_GT_OQ);
            let e = _mm256_and_ps(_mm256_mul_ps(p, pow2k), mask_ok);
            _mm256_storeu_ps(row.add(j), e);
            vsum = _mm256_add_ps(vsum, e);
        }
        j += 8;
    }
    // SAFETY: AVX2+FMA active.
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < len {
        // SAFETY: `j < len`.
        unsafe {
            let e = fast_exp_neg_f32(*row.add(j) - max_v);
            *row.add(j) = e;
            sum += e;
        }
        j += 1;
    }

    if !(sum > 0.0) {
        // SAFETY: caller guarantees `row` is valid for `len` mutable f32s.
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }

    // 3. Vectorized normalize
    let inv = 1.0f32 / sum;
    let v_inv = _mm256_set1_ps(inv);
    let mut k = 0usize;
    while k + 16 <= len {
        // SAFETY: `k + 16 <= len`.
        unsafe {
            let p0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(k)), v_inv);
            let p1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(k + 8)), v_inv);
            _mm256_storeu_ps(row.add(k), p0);
            _mm256_storeu_ps(row.add(k + 8), p1);
        }
        k += 16;
    }
    while k + 8 <= len {
        // SAFETY: `k + 8 <= len`.
        unsafe {
            let p0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(k)), v_inv);
            _mm256_storeu_ps(row.add(k), p0);
        }
        k += 8;
    }
    while k < len {
        // SAFETY: `k < len`.
        unsafe { *row.add(k) *= inv };
        k += 1;
    }
    max_v + sum.ln()
}

// ============================================================================
// Explicit x86_64 AVX-512F Backend (MR=12, NR=32, 24 ZMM accumulators, 16-wide)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy, Default)]
pub struct Avx512FBackend;

#[cfg(target_arch = "x86_64")]
impl Avx512FBackend {
    pub const VTABLE: SimdKernelVTable = SimdKernelVTable {
        isa: CpuIsaLevel::Avx512F,
        preferred_mr: 12,
        preferred_nr: 32,
        vlen_f32_hint: 16,
        f16_to_f32_slice: scalar_f16_to_f32,
        f32_to_f16_slice: scalar_f32_to_f16,
        bf16_to_f32_slice: avx2_bf16_to_f32,
        f32_to_bf16_slice: avx2_f32_to_bf16_rne,
        fp8_e4m3fn_decode_f32: avx2_fp8_e4m3fn_decode,
        dot_f32: avx512_dot_f32,
        axpy_f32: avx512_axpy_f32,
        gemm_ukernel_f32: avx512_gemm_ukernel_12x32,
        dot_q4_0_f32: avx2_dot_q4_0_f32,
        dot_mxfp4_f32: avx2_dot_mxfp4_f32,
        softmax_row_f32: avx512_softmax_row_f32,
    };

    pub const VTABLE_F16C: SimdKernelVTable = SimdKernelVTable {
        f16_to_f32_slice: avx2_f16c_f16_to_f32,
        f32_to_f16_slice: avx2_f16c_f32_to_f16,
        ..Self::VTABLE
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        unsafe {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(i + 16)),
                _mm512_loadu_ps(b.add(i + 16)),
                acc1,
            );
        }
        i += 32;
    }
    let mut acc = _mm512_add_ps(acc0, acc1);
    while i + 16 <= len {
        unsafe {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc);
        }
        i += 16;
    }
    let mut total = _mm512_reduce_add_ps(acc);
    while i < len {
        unsafe { total += *a.add(i) * *b.add(i) };
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_axpy_f32(alpha: f32, x: *const f32, y: *mut f32, len: usize) {
    use core::arch::x86_64::*;
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let vy = _mm512_loadu_ps(y.add(i));
            let vx = _mm512_loadu_ps(x.add(i));
            _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(va, vx, vy));
        }
        i += 16;
    }
    while i < len {
        unsafe { *y.add(i) += alpha * *x.add(i) };
        i += 1;
    }
}

/// Explicit x86_64 AVX-512F 12×32 BLIS GEMM microkernel (24 ZMM accumulators, 4-way K-unroll).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_gemm_ukernel_12x32(
    kc: usize,
    alpha: f32,
    ap: *const f32,
    bp: *const f32,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use core::arch::x86_64::*;
    let mut c00 = _mm512_setzero_ps(); let mut c01 = _mm512_setzero_ps();
    let mut c10 = _mm512_setzero_ps(); let mut c11 = _mm512_setzero_ps();
    let mut c20 = _mm512_setzero_ps(); let mut c21 = _mm512_setzero_ps();
    let mut c30 = _mm512_setzero_ps(); let mut c31 = _mm512_setzero_ps();
    let mut c40 = _mm512_setzero_ps(); let mut c41 = _mm512_setzero_ps();
    let mut c50 = _mm512_setzero_ps(); let mut c51 = _mm512_setzero_ps();
    let mut c60 = _mm512_setzero_ps(); let mut c61 = _mm512_setzero_ps();
    let mut c70 = _mm512_setzero_ps(); let mut c71 = _mm512_setzero_ps();
    let mut c80 = _mm512_setzero_ps(); let mut c81 = _mm512_setzero_ps();
    let mut c90 = _mm512_setzero_ps(); let mut c91 = _mm512_setzero_ps();
    let mut ca0 = _mm512_setzero_ps(); let mut ca1 = _mm512_setzero_ps();
    let mut cb0 = _mm512_setzero_ps(); let mut cb1 = _mm512_setzero_ps();

    for p in 0..kc {
        unsafe {
            let bp_row = bp.add(p * 32);
            let b0 = _mm512_loadu_ps(bp_row);
            let b1 = _mm512_loadu_ps(bp_row.add(16));
            let ap_row = ap.add(p * 12);
            macro_rules! fma_row {
                ($idx:expr, $r0:ident, $r1:ident) => {
                    let a = _mm512_set1_ps(*ap_row.add($idx));
                    $r0 = _mm512_fmadd_ps(a, b0, $r0);
                    $r1 = _mm512_fmadd_ps(a, b1, $r1);
                };
            }
            fma_row!(0, c00, c01); fma_row!(1, c10, c11);
            fma_row!(2, c20, c21); fma_row!(3, c30, c31);
            fma_row!(4, c40, c41); fma_row!(5, c50, c51);
            fma_row!(6, c60, c61); fma_row!(7, c70, c71);
            fma_row!(8, c80, c81); fma_row!(9, c90, c91);
            fma_row!(10, ca0, ca1); fma_row!(11, cb0, cb1);
        }
    }

    let va = _mm512_set1_ps(alpha);
    let vb = _mm512_set1_ps(beta);
    let rows = [
        (c00, c01), (c10, c11), (c20, c21), (c30, c31),
        (c40, c41), (c50, c51), (c60, c61), (c70, c71),
        (c80, c81), (c90, c91), (ca0, ca1), (cb0, cb1),
    ];
    if beta == 0.0 {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            unsafe {
                let row_ptr = c.add(r * ldc);
                _mm512_storeu_ps(row_ptr, _mm512_mul_ps(va, v0));
                _mm512_storeu_ps(row_ptr.add(16), _mm512_mul_ps(va, v1));
            }
        }
    } else {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            unsafe {
                let row_ptr = c.add(r * ldc);
                let old0 = _mm512_loadu_ps(row_ptr);
                let old1 = _mm512_loadu_ps(row_ptr.add(16));
                _mm512_storeu_ps(row_ptr, _mm512_fmadd_ps(va, v0, _mm512_mul_ps(vb, old0)));
                _mm512_storeu_ps(row_ptr.add(16), _mm512_fmadd_ps(va, v1, _mm512_mul_ps(vb, old1)));
            }
        }
    }
}

/// Explicit x86_64 AVX-512F 16-wide in-place row softmax (degree-5 minimax exp).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_softmax_row_f32(row: *mut f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    if len == 0 {
        return f32::NEG_INFINITY;
    }
    let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe { vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(row.add(i))) };
        i += 16;
    }
    let mut max_v = _mm512_reduce_max_ps(vmax);
    while i < len {
        let v = unsafe { *row.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    if !max_v.is_finite() {
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }

    let v_max = _mm512_set1_ps(max_v);
    let v_min_x = _mm512_set1_ps(-87.33654f32);
    let v_log2e = _mm512_set1_ps(1.4426950408889634f32);
    let v_ln2_hi = _mm512_set1_ps(0.693145751953125f32);
    let v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f32);
    let v_c5 = _mm512_set1_ps(0.008333334f32);
    let v_c4 = _mm512_set1_ps(0.041666668f32);
    let v_c3 = _mm512_set1_ps(0.16666667f32);
    let v_c2 = _mm512_set1_ps(0.5f32);
    let v_one = _mm512_set1_ps(1.0f32);
    let v_zero = _mm512_setzero_ps();
    let v_127 = _mm512_set1_epi32(127);

    let mut vsum = _mm512_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= len {
        unsafe {
            let x = _mm512_sub_ps(_mm512_loadu_ps(row.add(j)), v_max);
            let xc = _mm512_max_ps(x, v_min_x);
            let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(xc, v_log2e));
            let r = _mm512_fnmadd_ps(k, v_ln2_lo, _mm512_fnmadd_ps(k, v_ln2_hi, xc));
            let p = _mm512_fmadd_ps(r, v_c5, v_c4);
            let p = _mm512_fmadd_ps(r, p, v_c3);
            let p = _mm512_fmadd_ps(r, p, v_c2);
            let p = _mm512_fmadd_ps(r, p, v_one);
            let p = _mm512_fmadd_ps(r, p, v_one);
            let ki = _mm512_add_epi32(_mm512_cvtps_epi32(k), v_127);
            let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
            let mask_ok = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, v_min_x);
            let e = _mm512_mask_mul_ps(v_zero, mask_ok, p, pow2k);
            _mm512_storeu_ps(row.add(j), e);
            vsum = _mm512_add_ps(vsum, e);
        }
        j += 16;
    }
    let mut sum = _mm512_reduce_add_ps(vsum);
    while j < len {
        unsafe {
            let e = fast_exp_neg_f32(*row.add(j) - max_v);
            *row.add(j) = e;
            sum += e;
        }
        j += 1;
    }
    if !(sum > 0.0) {
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }
    let inv = 1.0f32 / sum;
    let v_inv = _mm512_set1_ps(inv);
    let mut k = 0usize;
    while k + 16 <= len {
        unsafe {
            _mm512_storeu_ps(row.add(k), _mm512_mul_ps(_mm512_loadu_ps(row.add(k)), v_inv));
        }
        k += 16;
    }
    while k < len {
        unsafe { *row.add(k) *= inv };
        k += 1;
    }
    max_v + sum.ln()
}
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone, Copy, Default)]
pub struct NeonBackend;

#[cfg(target_arch = "aarch64")]
impl NeonBackend {
    pub const VTABLE: SimdKernelVTable = SimdKernelVTable {
        isa: CpuIsaLevel::Neon,
        preferred_mr: 4,
        preferred_nr: 8,
        vlen_f32_hint: 4,
        f16_to_f32_slice: scalar_f16_to_f32,
        f32_to_f16_slice: scalar_f32_to_f16,
        bf16_to_f32_slice: scalar_bf16_to_f32,
        f32_to_bf16_slice: scalar_f32_to_bf16,
        fp8_e4m3fn_decode_f32: scalar_fp8_e4m3fn_decode,
        dot_f32: neon_dot_f32,
        axpy_f32: neon_axpy_f32,
        gemm_ukernel_f32: neon_gemm_ukernel_4x8,
        dot_q4_0_f32: scalar_dot_q4_0_f32,
        dot_mxfp4_f32: scalar_dot_mxfp4_f32,
        softmax_row_f32: neon_softmax_row_f32,
    };
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        }
        i += 8;
    }
    let mut acc = vaddq_f32(acc0, acc1);
    while i + 4 <= len {
        unsafe {
            acc = vfmaq_f32(acc, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        }
        i += 4;
    }
    let mut total = vaddvq_f32(acc);
    while i < len {
        unsafe { total += *a.add(i) * *b.add(i) };
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_axpy_f32(alpha: f32, x: *const f32, y: *mut f32, len: usize) {
    use core::arch::aarch64::*;
    let va = vdupq_n_f32(alpha);
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let vy = vld1q_f32(y.add(i));
            let vx = vld1q_f32(x.add(i));
            vst1q_f32(y.add(i), vfmaq_f32(vy, va, vx));
        }
        i += 4;
    }
    while i < len {
        unsafe { *y.add(i) += alpha * *x.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_gemm_ukernel_4x8(
    kc: usize,
    alpha: f32,
    ap: *const f32,
    bp: *const f32,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use core::arch::aarch64::*;
    let mut c00 = vdupq_n_f32(0.0);
    let mut c01 = vdupq_n_f32(0.0);
    let mut c10 = vdupq_n_f32(0.0);
    let mut c11 = vdupq_n_f32(0.0);
    let mut c20 = vdupq_n_f32(0.0);
    let mut c21 = vdupq_n_f32(0.0);
    let mut c30 = vdupq_n_f32(0.0);
    let mut c31 = vdupq_n_f32(0.0);

    for p in 0..kc {
        unsafe {
            let av = vld1q_f32(ap.add(p * 4));
            let bp_row = bp.add(p * 8);
            let b0 = vld1q_f32(bp_row);
            let b1 = vld1q_f32(bp_row.add(4));
            c00 = vfmaq_laneq_f32::<0>(c00, b0, av);
            c01 = vfmaq_laneq_f32::<0>(c01, b1, av);
            c10 = vfmaq_laneq_f32::<1>(c10, b0, av);
            c11 = vfmaq_laneq_f32::<1>(c11, b1, av);
            c20 = vfmaq_laneq_f32::<2>(c20, b0, av);
            c21 = vfmaq_laneq_f32::<2>(c21, b1, av);
            c30 = vfmaq_laneq_f32::<3>(c30, b0, av);
            c31 = vfmaq_laneq_f32::<3>(c31, b1, av);
        }
    }

    let va = vdupq_n_f32(alpha);
    let vb = vdupq_n_f32(beta);
    let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
    if beta == 0.0 {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            unsafe {
                let row_ptr = c.add(r * ldc);
                vst1q_f32(row_ptr, vmulq_f32(va, v0));
                vst1q_f32(row_ptr.add(4), vmulq_f32(va, v1));
            }
        }
    } else {
        for (r, (v0, v1)) in rows.into_iter().enumerate() {
            unsafe {
                let row_ptr = c.add(r * ldc);
                let old0 = vld1q_f32(row_ptr);
                let old1 = vld1q_f32(row_ptr.add(4));
                vst1q_f32(row_ptr, vfmaq_f32(vmulq_f32(vb, old0), va, v0));
                vst1q_f32(row_ptr.add(4), vfmaq_f32(vmulq_f32(vb, old1), va, v1));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_softmax_row_f32(row: *mut f32, len: usize) -> f32 {
    use core::arch::aarch64::*;
    if len == 0 {
        return f32::NEG_INFINITY;
    }
    let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe { vmax = vmaxq_f32(vmax, vld1q_f32(row.add(i))) };
        i += 4;
    }
    let mut max_v = vmaxvq_f32(vmax);
    while i < len {
        let v = unsafe { *row.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    if !max_v.is_finite() {
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }

    let v_max = vdupq_n_f32(max_v);
    let v_min_x = vdupq_n_f32(-87.33654f32);
    let v_log2e = vdupq_n_f32(1.4426950408889634f32);
    let v_ln2_hi = vdupq_n_f32(0.693145751953125f32);
    let v_ln2_lo = vdupq_n_f32(1.428606765330187e-6f32);
    let v_c5 = vdupq_n_f32(0.008333334f32);
    let v_c4 = vdupq_n_f32(0.041666668f32);
    let v_c3 = vdupq_n_f32(0.16666667f32);
    let v_c2 = vdupq_n_f32(0.5f32);
    let v_one = vdupq_n_f32(1.0f32);
    let v_127 = vdupq_n_s32(127);

    let mut vsum = vdupq_n_f32(0.0);
    let mut j = 0usize;
    while j + 4 <= len {
        unsafe {
            let x = vsubq_f32(vld1q_f32(row.add(j)), v_max);
            let xc = vmaxq_f32(x, v_min_x);
            let k = vrndnq_f32(vmulq_f32(xc, v_log2e));
            let r = vfmsq_f32(vfmsq_f32(xc, k, v_ln2_hi), k, v_ln2_lo);
            let p = vfmaq_f32(v_c4, r, v_c5);
            let p = vfmaq_f32(v_c3, r, p);
            let p = vfmaq_f32(v_c2, r, p);
            let p = vfmaq_f32(v_one, r, p);
            let p = vfmaq_f32(v_one, r, p);
            let ki = vaddq_s32(vcvtnq_s32_f32(k), v_127);
            let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ki));
            let mask_ok = vcgtq_f32(x, v_min_x);
            let e = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(p, pow2k)), mask_ok));
            vst1q_f32(row.add(j), e);
            vsum = vaddq_f32(vsum, e);
        }
        j += 4;
    }
    let mut sum = vaddvq_f32(vsum);
    while j < len {
        unsafe {
            let e = fast_exp_neg_f32(*row.add(j) - max_v);
            *row.add(j) = e;
            sum += e;
        }
        j += 1;
    }
    if !(sum > 0.0) {
        unsafe { core::slice::from_raw_parts_mut(row, len).fill(0.0) };
        return f32::NEG_INFINITY;
    }
    let inv = 1.0f32 / sum;
    let v_inv = vdupq_n_f32(inv);
    let mut k = 0usize;
    while k + 4 <= len {
        unsafe {
            vst1q_f32(row.add(k), vmulq_f32(vld1q_f32(row.add(k)), v_inv));
        }
        k += 4;
    }
    while k < len {
        unsafe { *row.add(k) *= inv };
        k += 1;
    }
    max_v + sum.ln()
}

// ============================================================================
// BLIS Cache-Blocked GEMM (row-major C[m x n] = alpha * A[m x k] * B[k x n] + beta * C)
// ============================================================================

/// High-throughput cache-blocked BLIS GEMM dispatching through `SimdKernelVTable::global()`.
pub fn blis_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    let vt = SimdKernelVTable::global();
    let mr = vt.preferred_mr as usize;
    let nr = vt.preferred_nr as usize;
    let kc_max = 256usize;
    let mc_max = ((72 / mr).max(1)) * mr;
    let nc_max = ((256 / nr).max(1)) * nr;

    std::thread_local! {
        static BLIS_PACK_SCRATCH: core::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> =
            const { core::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }

    BLIS_PACK_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref mut a_pack, ref mut b_pack, ref mut c_tile) = *guard;
        let a_need = m.min(mc_max).div_ceil(mr) * mr * k.min(kc_max);
        let b_need = n.min(nc_max).div_ceil(nr) * nr * k.min(kc_max);
        let c_need = mr * nr;
        if a_pack.len() < a_need {
            a_pack.resize(a_need, 0.0f32);
        }
        if b_pack.len() < b_need {
            b_pack.resize(b_need, 0.0f32);
        }
        if c_tile.len() < c_need {
            c_tile.resize(c_need, 0.0f32);
        }

        for jc in (0..n).step_by(nc_max) {
            let nc = (n - jc).min(nc_max);
            for pc in (0..k).step_by(kc_max) {
                let kc = (k - pc).min(kc_max);
                let cur_beta = if pc == 0 { beta } else { 1.0 };

                // Pack B[pc..pc+kc, jc..jc+nc] into micro-panels of width `nr`.
                let mut b_off = 0usize;
                for jr in (0..nc).step_by(nr) {
                    let nr_eff = (nc - jr).min(nr);
                    for p in 0..kc {
                        let src_row = (pc + p) * ldb + jc + jr;
                        b_pack[b_off..b_off + nr_eff].copy_from_slice(&b[src_row..src_row + nr_eff]);
                        if nr_eff < nr {
                            b_pack[b_off + nr_eff..b_off + nr].fill(0.0);
                        }
                        b_off += nr;
                    }
                }

                for ic in (0..m).step_by(mc_max) {
                    let mc = (m - ic).min(mc_max);

                    // Pack A[ic..ic+mc, pc..pc+kc] into micro-panels of height `mr`.
                    let mut a_off = 0usize;
                    for ir in (0..mc).step_by(mr) {
                        let mr_eff = (mc - ir).min(mr);
                        for p in 0..kc {
                            for r in 0..mr_eff {
                                a_pack[a_off + r] = a[(ic + ir + r) * lda + pc + p];
                            }
                            for r in mr_eff..mr {
                                a_pack[a_off + r] = 0.0;
                            }
                            a_off += mr;
                        }
                    }

                    // Macro-kernel loop over micro-tiles (ir, jr).
                    let mut b_panel_idx = 0usize;
                    for jr in (0..nc).step_by(nr) {
                        let nr_eff = (nc - jr).min(nr);
                        // SAFETY: `b_pack` has capacity `>= b_need` and `b_panel_idx * kc * nr` is in-bounds for the packed B micro-panel.
                        let bp_ptr = unsafe { b_pack.as_ptr().add(b_panel_idx * kc * nr) };
                        let mut a_panel_idx = 0usize;
                        for ir in (0..mc).step_by(mr) {
                            let mr_eff = (mc - ir).min(mr);
                            // SAFETY: `a_pack` has capacity `>= a_need` and `a_panel_idx * kc * mr` is in-bounds for the packed A micro-panel.
                            let ap_ptr = unsafe { a_pack.as_ptr().add(a_panel_idx * kc * mr) };
                            if mr_eff == mr && nr_eff == nr {
                                // SAFETY: full `(mr x nr)` interior tile fits inside `c[ic+ir..ic+ir+mr, jc+jr..jc+jr+nr]` with packed panels of `kc` depth.
                                unsafe {
                                    let c_ptr = c.as_mut_ptr().add((ic + ir) * ldc + jc + jr);
                                    (vt.gemm_ukernel_f32)(kc, alpha, ap_ptr, bp_ptr, cur_beta, c_ptr, ldc);
                                }
                            } else {
                                // Edge tile via scratch `c_tile`.
                                if cur_beta != 0.0 {
                                    for r in 0..mr_eff {
                                        let src_row = (ic + ir + r) * ldc + jc + jr;
                                        c_tile[r * nr..r * nr + nr_eff]
                                            .copy_from_slice(&c[src_row..src_row + nr_eff]);
                                    }
                                }
                                // SAFETY: `c_tile` has `mr * nr` f32s with row stride `nr`, matching `vt.gemm_ukernel_f32` micro-tile bounds.
                                unsafe {
                                    (vt.gemm_ukernel_f32)(
                                        kc,
                                        alpha,
                                        ap_ptr,
                                        bp_ptr,
                                        cur_beta,
                                        c_tile.as_mut_ptr(),
                                        nr,
                                    );
                                }
                                for r in 0..mr_eff {
                                    let dst_row = (ic + ir + r) * ldc + jc + jr;
                                    c[dst_row..dst_row + nr_eff]
                                        .copy_from_slice(&c_tile[r * nr..r * nr + nr_eff]);
                                }
                            }
                            a_panel_idx += 1;
                        }
                        b_panel_idx += 1;
                    }
                }
            }
        }
    });
}

/// Multi-core shared-B-panel BLIS GEMM across any CPU ISA (`AVX2`/`NEON`/`Scalar`).
///
/// Packs each `B[pc..pc+kc, jc..jc+nc]` L3-resident macro-panel ONCE (in parallel across `jr`
/// micro-panels into a pooled buffer) and shares it read-only across all worker threads computing
/// disjoint `M` row blocks with thread-local L2-resident `A` panels.
#[allow(clippy::too_many_arguments)]
pub fn blis_gemm_f32_parallel(
    pool: &crate::cpu::pool::CpuWorkStealingPool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let vt = SimdKernelVTable::global();
    let mr = vt.preferred_mr as usize;
    let nr = vt.preferred_nr as usize;
    let n_threads = pool.num_threads();

    // Small matrices: single-threaded avoids barrier overhead completely.
    if n_threads <= 1 || m * n * k < 65_536 {
        blis_gemm_f32(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }

    // Medium matrices (e.g. 512x512): 1-barrier row-block parallel dispatch avoids multi-barrier overhead.
    if m * n <= 262_144 {
        let row_blocks = m.div_ceil(mr);
        let grain = (row_blocks / n_threads).max(1);
        let c_base = c.as_mut_ptr() as usize;
        pool.parallel_for(row_blocks, grain, |rb_start, rb_end| {
            let r0 = rb_start * mr;
            let r1 = (rb_end * mr).min(m);
            let m_sub = r1 - r0;
            if m_sub == 0 {
                return;
            }
            let a_sub = &a[r0 * lda..];
            // SAFETY: disjoint row slices `[r0..r1)` of `c` across workers.
            let c_sub = unsafe {
                core::slice::from_raw_parts_mut((c_base as *mut f32).add(r0 * ldc), m_sub * ldc)
            };
            blis_gemm_f32(m_sub, n, k, alpha, a_sub, lda, b, ldb, beta, c_sub, ldc);
        });
        return;
    }

    let kc_max = 256usize;
    let nc_max = ((1024 / nr).max(1)) * nr;
    let mc_max = ((72 / mr).max(1)) * mr;

    static SHARED_B_PACK: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(Vec::new());
    std::thread_local! {
        static WORKER_A_SCRATCH: core::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { core::cell::RefCell::new((Vec::new(), Vec::new())) };
    }

    let mut b_pack = SHARED_B_PACK
        .lock()
        .map(|mut g| core::mem::take(&mut *g))
        .unwrap_or_default();
    let b_need = n.min(nc_max).div_ceil(nr) * nr * k.min(kc_max);
    if b_pack.len() < b_need {
        b_pack.resize(b_need, 0.0f32);
    }

    let row_blocks = m.div_ceil(mr);
    let c_base = c.as_mut_ptr() as usize;

    for jc in (0..n).step_by(nc_max) {
        let nc = (n - jc).min(nc_max);
        let n_b_panels = nc.div_ceil(nr);
        for pc in (0..k).step_by(kc_max) {
            let kc = (k - pc).min(kc_max);
            let cur_beta = if pc == 0 { beta } else { 1.0 };

            // 1. Pack B[pc..pc+kc, jc..jc+nc] ONCE in parallel across `n_b_panels` micro-panels.
            let panel_len = kc * nr;
            pool.parallel_for_chunks_mut(
                &mut b_pack[..n_b_panels * panel_len],
                panel_len,
                1,
                |b_panel_idx, dst_panel| {
                    let jr = b_panel_idx * nr;
                    let nr_eff = (nc - jr).min(nr);
                    for p in 0..kc {
                        let src_row = (pc + p) * ldb + jc + jr;
                        let dst_off = p * nr;
                        dst_panel[dst_off..dst_off + nr_eff]
                            .copy_from_slice(&b[src_row..src_row + nr_eff]);
                        if nr_eff < nr {
                            dst_panel[dst_off + nr_eff..dst_off + nr].fill(0.0);
                        }
                    }
                },
            );

            // 2. Parallel M-dimension macro-kernel sharing read-only `b_pack` in L3!
            let b_pack_ref = &b_pack[..n_b_panels * panel_len];
            pool.parallel_for(row_blocks, 1, |rb_start, rb_end| {
                let r0 = rb_start * mr;
                let r1 = (rb_end * mr).min(m);
                let m_sub = r1 - r0;
                if m_sub == 0 {
                    return;
                }
                WORKER_A_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let (ref mut a_pack, ref mut c_tile) = *guard;
                    let a_need = m_sub.min(mc_max).div_ceil(mr) * mr * kc;
                    if a_pack.len() < a_need {
                        a_pack.resize(a_need, 0.0f32);
                    }
                    if c_tile.len() < mr * nr {
                        c_tile.resize(mr * nr, 0.0f32);
                    }

                    for ic_rel in (0..m_sub).step_by(mc_max) {
                        let ic = r0 + ic_rel;
                        let mc = (m_sub - ic_rel).min(mc_max);

                        let mut a_off = 0usize;
                        for ir in (0..mc).step_by(mr) {
                            let mr_eff = (mc - ir).min(mr);
                            for p in 0..kc {
                                for r in 0..mr_eff {
                                    a_pack[a_off + r] = a[(ic + ir + r) * lda + pc + p];
                                }
                                for r in mr_eff..mr {
                                    a_pack[a_off + r] = 0.0;
                                }
                                a_off += mr;
                            }
                        }

                        for b_panel_idx in 0..n_b_panels {
                            let jr = b_panel_idx * nr;
                            let nr_eff = (nc - jr).min(nr);
                            // SAFETY: `b_panel_idx < n_b_panels` and `b_pack_ref.len() == n_b_panels * kc * nr`.
                            let bp_ptr = unsafe { b_pack_ref.as_ptr().add(b_panel_idx * panel_len) };
                            let mut a_panel_idx = 0usize;
                            for ir in (0..mc).step_by(mr) {
                                let mr_eff = (mc - ir).min(mr);
                                // SAFETY: `a_pack` has capacity `>= a_need` for this `mc` block.
                                let ap_ptr = unsafe { a_pack.as_ptr().add(a_panel_idx * kc * mr) };
                                if mr_eff == mr && nr_eff == nr {
                                    // SAFETY: workers own disjoint row ranges `[r0..r1)` of `c`.
                                    unsafe {
                                        let c_ptr = (c_base as *mut f32)
                                            .add((ic + ir) * ldc + jc + jr);
                                        (vt.gemm_ukernel_f32)(
                                            kc, alpha, ap_ptr, bp_ptr, cur_beta, c_ptr, ldc,
                                        );
                                    }
                                } else {
                                    // SAFETY: workers own disjoint row ranges `[r0..r1)` of `c`.
                                    unsafe {
                                        let c_raw = c_base as *mut f32;
                                        if cur_beta != 0.0 {
                                            for r in 0..mr_eff {
                                                let src = c_raw.add((ic + ir + r) * ldc + jc + jr);
                                                core::ptr::copy_nonoverlapping(
                                                    src,
                                                    c_tile.as_mut_ptr().add(r * nr),
                                                    nr_eff,
                                                );
                                            }
                                        }
                                        (vt.gemm_ukernel_f32)(
                                            kc,
                                            alpha,
                                            ap_ptr,
                                            bp_ptr,
                                            cur_beta,
                                            c_tile.as_mut_ptr(),
                                            nr,
                                        );
                                        for r in 0..mr_eff {
                                            let dst = c_raw.add((ic + ir + r) * ldc + jc + jr);
                                            core::ptr::copy_nonoverlapping(
                                                c_tile.as_ptr().add(r * nr),
                                                dst,
                                                nr_eff,
                                            );
                                        }
                                    }
                                }
                                a_panel_idx += 1;
                            }
                        }
                    }
                });
            });
        }
    }

    if let Ok(mut g) = SHARED_B_PACK.lock() {
        if b_pack.capacity() > g.capacity() {
            *g = b_pack;
        }
    }
}
