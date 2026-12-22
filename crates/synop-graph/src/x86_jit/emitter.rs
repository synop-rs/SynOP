use synop_compute::{ComputeError, ComputeResult};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

use super::asm::{
    FAST_VREG_COUNT, R8, R9, R10, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP,
    SCRATCH0, SCRATCH1, SCRATCH2, SCRATCH3, SPILL_TMP_A, SPILL_TMP_B, VREG_SPILL_BASE, X86Asm,
    YMM_SS_ACC,
};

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
