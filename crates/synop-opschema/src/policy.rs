//! Module `013`: `FiveAxisNumericPolicy` (`12B` with per-operand `fp32_coord_operand_mask: u16`),
//! `PrecisionPolicy`, `DenormalMode`, `SdpaBackendPref`, `ExecutionContext` (`32B repr(C)`),
//! `ExecutionMode`, `CompileStance`, `DeviceCapabilitiesSummary` (`88B no_std`), and `CompileContext<'a>` (`64B`).

use synop_dtype::ScalarDType;

use crate::descriptor::{OpCode, OpFlags, OpSchemaError};
use crate::handles::DeviceHandle;

/// 1/9 — Backend-agnostic 5-axis numerical safety SSOT (`12B`, `.rodata const`).
///
/// Axes:
/// 1. Input promotion rule (`PROMOTE_*`)
/// 2. Low-precision execution allow-list (`ALLOW_*`)
/// 3. Coordinate & auxiliary safety guard (`GUARD_*` + per-operand `fp32_coord_operand_mask`)
/// 4. Forward & reduction accumulation dtype
/// 5. Backward accumulation dtype
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FiveAxisNumericPolicy {
    pub input_promote_rule: u8,         // [0..1]
    pub coord_and_aux_guard: u8,        // [1..2]
    pub low_prec_allow_mask: u16,       // [2..4]
    pub fp32_coord_operand_mask: u16,   // [4..6] bit `i` => arg `i` pinned to FP32/FP64
    pub fwd_accum_dtype: ScalarDType,   // [6..7]
    pub bwd_accum_dtype: ScalarDType,   // [7..8]
    pub min_reduce_dtype: ScalarDType,  // [8..9]
    pub _pad: [u8; 3],                  // [9..12]
}
const _: () = {
    assert!(core::mem::size_of::<FiveAxisNumericPolicy>() == 12);
    assert!(core::mem::align_of::<FiveAxisNumericPolicy>() == 2);
};

impl FiveAxisNumericPolicy {
    // Axis 1: Input promotion
    pub const PROMOTE_STANDARD: u8 = 0;
    pub const PROMOTE_KEEP_FP32: u8 = 1;
    pub const PROMOTE_KEEP_COORD_FP32: u8 = 2;
    pub const PROMOTE_PRESERVE_EXACT: u8 = 3;

    // Axis 2: Low-precision execution allow-list
    pub const ALLOW_NONE: u16 = 0;
    pub const ALLOW_F16: u16 = 1 << 0;
    pub const ALLOW_BF16: u16 = 1 << 1;
    pub const ALLOW_TF32: u16 = 1 << 2;
    pub const ALLOW_F8E4M3FN: u16 = 1 << 3;
    pub const ALLOW_F8E5M2: u16 = 1 << 4;
    pub const ALLOW_F8_FNUZ: u16 = 1 << 5;
    pub const ALLOW_BLOCK_QUANT: u16 = 1 << 6;
    pub const ALLOW_BITPACKED1: u16 = 1 << 7;

    // Axis 3: Coordinate & auxiliary protection
    pub const GUARD_NONE: u8 = 0;
    pub const GUARD_FP32_COORD_REQUIRED: u8 = 1 << 0;
    pub const GUARD_NO_COMPLEX_DOWNCAST: u8 = 1 << 1;
    pub const GUARD_PRESERVE_EXACT_INT: u8 = 1 << 2;

    // Canonical `.rodata` presets
    pub const STRICT_FP32: Self = Self {
        input_promote_rule: Self::PROMOTE_KEEP_FP32,
        coord_and_aux_guard: Self::GUARD_NONE,
        low_prec_allow_mask: Self::ALLOW_NONE,
        fp32_coord_operand_mask: 0,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    pub const STANDARD_MIXED: Self = Self {
        input_promote_rule: Self::PROMOTE_STANDARD,
        coord_and_aux_guard: Self::GUARD_NONE,
        low_prec_allow_mask: Self::ALLOW_F16
            | Self::ALLOW_BF16
            | Self::ALLOW_TF32
            | Self::ALLOW_F8E4M3FN
            | Self::ALLOW_F8E5M2
            | Self::ALLOW_F8_FNUZ,
        fp32_coord_operand_mask: 0,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    pub const QUANT_MATMUL: Self = Self {
        input_promote_rule: Self::PROMOTE_STANDARD,
        coord_and_aux_guard: Self::GUARD_NONE,
        low_prec_allow_mask: Self::ALLOW_F16
            | Self::ALLOW_BF16
            | Self::ALLOW_F8E4M3FN
            | Self::ALLOW_F8E5M2
            | Self::ALLOW_F8_FNUZ
            | Self::ALLOW_BLOCK_QUANT
            | Self::ALLOW_BITPACKED1,
        fp32_coord_operand_mask: 0,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    pub const PRESERVE_EXACT: Self = Self {
        input_promote_rule: Self::PROMOTE_PRESERVE_EXACT,
        coord_and_aux_guard: Self::GUARD_PRESERVE_EXACT_INT,
        low_prec_allow_mask: Self::ALLOW_F16
            | Self::ALLOW_BF16
            | Self::ALLOW_F8E4M3FN
            | Self::ALLOW_BLOCK_QUANT
            | Self::ALLOW_BITPACKED1,
        fp32_coord_operand_mask: 0,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    pub const SPECTRAL_COMPLEX: Self = Self {
        input_promote_rule: Self::PROMOTE_KEEP_FP32,
        coord_and_aux_guard: Self::GUARD_NO_COMPLEX_DOWNCAST,
        low_prec_allow_mask: Self::ALLOW_NONE,
        fp32_coord_operand_mask: 0,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    /// Deformable sampling (`arg[1]` sampling offsets/grid pinned to FP32/FP64).
    pub const DEFORMABLE_FP32_COORD: Self = Self {
        input_promote_rule: Self::PROMOTE_KEEP_COORD_FP32,
        coord_and_aux_guard: Self::GUARD_FP32_COORD_REQUIRED,
        low_prec_allow_mask: Self::ALLOW_F16 | Self::ALLOW_BF16 | Self::ALLOW_F8E4M3FN,
        fp32_coord_operand_mask: 1 << 1,
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    /// Spatial point-cloud indexing (`arg[0]` & `arg[1]` coordinates pinned to FP32/FP64).
    pub const SPATIAL_FP32_COORD: Self = Self {
        input_promote_rule: Self::PROMOTE_KEEP_COORD_FP32,
        coord_and_aux_guard: Self::GUARD_FP32_COORD_REQUIRED,
        low_prec_allow_mask: Self::ALLOW_NONE,
        fp32_coord_operand_mask: (1 << 0) | (1 << 1),
        fwd_accum_dtype: ScalarDType::F32,
        bwd_accum_dtype: ScalarDType::F32,
        min_reduce_dtype: ScalarDType::F32,
        _pad: [0; 3],
    };

    pub const fn forbids_coord_quantization(&self) -> bool {
        (self.coord_and_aux_guard & Self::GUARD_FP32_COORD_REQUIRED) != 0
    }

    pub const fn is_operand_fp32_pinned(&self, arg_index: u8) -> bool {
        if arg_index >= 16 {
            return false;
        }
        (self.fp32_coord_operand_mask & (1u16 << arg_index)) != 0
    }

    pub const fn assert_valid_for_flags(&self, flags: OpFlags) {
        if flags.contains(OpFlags::FP32_COORD_REQUIRED) {
            assert!(
                self.forbids_coord_quantization(),
                "FP32_COORD_REQUIRED op must set GUARD_FP32_COORD_REQUIRED"
            );
            assert!(
                self.fp32_coord_operand_mask != 0,
                "FP32_COORD_REQUIRED op must pin at least one operand in fp32_coord_operand_mask"
            );
            assert!(
                self.input_promote_rule == Self::PROMOTE_KEEP_COORD_FP32
                    || self.input_promote_rule == Self::PROMOTE_KEEP_FP32,
                "FP32_COORD_REQUIRED op must keep sampling coordinates >= FP32"
            );
        }
    }

    pub const fn validate_coord_dtype(
        &self,
        opcode: OpCode,
        arg_index: u8,
        actual: ScalarDType,
    ) -> Result<(), OpSchemaError> {
        if self.forbids_coord_quantization()
            && self.is_operand_fp32_pinned(arg_index)
            && !matches!(actual, ScalarDType::F32 | ScalarDType::F64)
        {
            return Err(OpSchemaError::Fp32CoordViolation {
                opcode,
                arg_index,
                actual,
            });
        }
        Ok(())
    }

    pub const fn resolve_compute_dtype(
        &self,
        input: ScalarDType,
        exec: &ExecutionContext,
        arg_index: u8,
    ) -> ScalarDType {
        if self.is_operand_fp32_pinned(arg_index) && self.forbids_coord_quantization() {
            return match input {
                ScalarDType::F64 => ScalarDType::F64,
                _ => ScalarDType::F32,
            };
        }
        if self.input_promote_rule == Self::PROMOTE_PRESERVE_EXACT {
            return input;
        }
        if self.input_promote_rule == Self::PROMOTE_KEEP_FP32 {
            return match input {
                ScalarDType::F64 => ScalarDType::F64,
                _ => ScalarDType::F32,
            };
        }
        match exec.precision {
            PrecisionPolicy::MixedBf16 if (self.low_prec_allow_mask & Self::ALLOW_BF16) != 0 => {
                ScalarDType::BF16
            }
            PrecisionPolicy::MixedFp16 if (self.low_prec_allow_mask & Self::ALLOW_F16) != 0 => {
                ScalarDType::F16
            }
            PrecisionPolicy::MixedFp8E4M3 | PrecisionPolicy::MixedFp8Hybrid
                if (self.low_prec_allow_mask & Self::ALLOW_F8E4M3FN) != 0 =>
            {
                ScalarDType::F8E4M3FN
            }
            PrecisionPolicy::Fp32Tf32 if (self.low_prec_allow_mask & Self::ALLOW_TF32) != 0 => {
                ScalarDType::TF32
            }
            PrecisionPolicy::Fp64Strict => ScalarDType::F64,
            _ => input,
        }
    }
}

/// 2/9 — Global execution precision preference (replaces TLS autocast).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum PrecisionPolicy {
    #[default]
    Fp32Strict = 0,
    Fp32Tf32 = 1,
    MixedFp16 = 2,
    MixedBf16 = 3,
    MixedFp8E4M3 = 4,
    MixedFp8Hybrid = 5,
    Fp64Strict = 6,
}

/// 3/9 — Subnormal handling scoped via `DenormalGuard`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum DenormalMode {
    #[default]
    Preserve = 0,
    FlushToZero = 1,
}

/// 4/9 — Capability-driven SDPA lowering preference.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum SdpaBackendPref {
    #[default]
    FlashAuto = 0,
    FlashOnly = 1,
    MemEfficient = 2,
    MathExact = 3,
    FlexBlockSparse = 4,
}

/// 5/9 — Immutable 32B `Copy` execution context explicitly plumbed across L0/L1 (0 TLS globals).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ExecutionContext {
    pub precision: PrecisionPolicy,  // [0..1]
    pub denormal: DenormalMode,      // [1..2]
    pub deterministic: bool,         // [2..3]
    pub flags: u8,                   // [3..4]
    pub sm_carveout: u16,            // [4..6]
    pub sdpa_pref: SdpaBackendPref,  // [6..7]
    pub _pad0: u8,                   // [7..8]
    pub probe_mask: u64,             // [8..16]
    pub scope_id: u64,               // [16..24]
    pub max_workspace_mib: u32,      // [24..28]
    pub _reserved: [u8; 4],          // [28..32]
}
const _: () = {
    assert!(core::mem::size_of::<ExecutionContext>() == 32);
    assert!(core::mem::align_of::<ExecutionContext>() == 8);
};

impl Default for ExecutionContext {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl ExecutionContext {
    pub const FLAG_ALLOW_TF32: u8 = 1 << 0;
    pub const FLAG_ALLOW_REDUCED_PREC_RED: u8 = 1 << 1;
    pub const FLAG_STRICT_NAN_CHECK: u8 = 1 << 2;

    pub const DEFAULT: Self = Self {
        precision: PrecisionPolicy::Fp32Strict,
        denormal: DenormalMode::Preserve,
        deterministic: false,
        flags: 0,
        sm_carveout: 0,
        sdpa_pref: SdpaBackendPref::FlashAuto,
        _pad0: 0,
        probe_mask: 0,
        scope_id: 0,
        max_workspace_mib: 0,
        _reserved: [0; 4],
    };
    pub const fn is_probe_disabled(&self) -> bool {
        self.probe_mask == 0
    }
    pub const fn with_precision(mut self, p: PrecisionPolicy) -> Self {
        self.precision = p;
        self
    }
    pub const fn with_deterministic(mut self, d: bool) -> Self {
        self.deterministic = d;
        self
    }
    pub const fn with_probe_mask(mut self, mask: u64) -> Self {
        self.probe_mask = mask;
        self
    }
    pub const fn with_tf32(mut self, allow: bool) -> Self {
        if allow {
            self.flags |= Self::FLAG_ALLOW_TF32;
        } else {
            self.flags &= !Self::FLAG_ALLOW_TF32;
        }
        self
    }
    #[inline]
    pub const fn allow_tf32(&self) -> bool {
        matches!(self.precision, PrecisionPolicy::Fp32Tf32)
            || (self.flags & Self::FLAG_ALLOW_TF32) != 0
    }
}

/// 6/9 — Graph recording vs immediate execution mode.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum ExecutionMode {
    #[default]
    Lazy = 0,
    Eager = 1,
}

/// 7/9 — Session-scoped JIT/AOT compilation stance.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum CompileStance {
    #[default]
    Default = 0,
    StaticOnly = 1,
    NoRecompile = 2,
    ForceEager = 3,
}

/// 8/9 — Acyclic `no_std` structured device capability snapshot (`88B Copy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeviceCapabilitiesSummary {
    pub owner: DeviceHandle,               // [0..8]
    pub arch_code: u32,                    // [8..12]
    pub arch_revision: u16,                // [12..14]
    pub warp_size: u16,                    // [14..16]
    pub compute_unit_count: u32,           // [16..20]
    pub shared_mem_per_block_bytes: u32,   // [20..24]
    pub max_threads_per_block: u32,        // [24..28]
    pub l2_cache_bytes: u32,               // [28..32]
    pub vmm_granularity_bytes: u64,        // [32..40]
    pub total_memory_bytes: u64,           // [40..48]
    pub peak_mem_bandwidth_gbps: u32,      // [48..52]
    pub max_alignment_bytes: u16,          // [52..54]
    pub cache_line_bytes: u16,             // [54..56]
    pub native_dtypes_mask: u64,           // [56..64]
    pub tensor_core_dtypes_mask: u64,      // [64..72]
    pub quant_hw_mask: u32,                // [72..76]
    pub compute_features: u32,             // [76..80]
    pub memory_features: u32,              // [80..84]
    pub collective_features: u32,          // [84..88]
}
const _: () = {
    assert!(core::mem::size_of::<DeviceCapabilitiesSummary>() == 88);
    assert!(core::mem::align_of::<DeviceCapabilitiesSummary>() == 8);
};

impl DeviceCapabilitiesSummary {
    pub const CFEAT_SDPA_FLASH: u32 = 1 << 0;
    pub const CFEAT_SCALED_GEMM: u32 = 1 << 1;
    pub const CFEAT_COOP_MATRIX: u32 = 1 << 2;
    pub const CFEAT_TMA: u32 = 1 << 3;
    pub const CFEAT_FP64_NATIVE: u32 = 1 << 4;
    pub const MFEAT_VMM: u32 = 1 << 0;
    pub const MFEAT_UMA: u32 = 1 << 1;
    pub const MFEAT_GRAPH_CAP: u32 = 1 << 2;
    pub const MFEAT_SYMM_MEM: u32 = 1 << 3;
    pub const MFEAT_RDMA: u32 = 1 << 4;

    pub const fn supports_native_dtype(&self, dt: ScalarDType) -> bool {
        (self.native_dtypes_mask & (1u64 << (dt as u8))) != 0
    }
    pub const fn supports_tensor_core(&self, dt: ScalarDType) -> bool {
        (self.tensor_core_dtypes_mask & (1u64 << (dt as u8))) != 0
    }
    pub const fn has_sdpa_flash(&self) -> bool {
        (self.compute_features & Self::CFEAT_SDPA_FLASH) != 0
    }
    pub const fn has_tma(&self) -> bool {
        (self.compute_features & Self::CFEAT_TMA) != 0
    }
}

/// 9/9 — Immutable 1-cache-line (`<= 64B`) compile context snapshot piped across IR/runtime passes.
#[derive(Clone, Copy, Debug)]
pub struct CompileContext<'a> {
    pub exec: ExecutionContext,
    pub active_probe_sig: u64,
    pub caps: &'a DeviceCapabilitiesSummary,
    pub eval_gen: u64,
    pub recompile_limits: (u16, u16),
    pub mode: ExecutionMode,
    pub stance: CompileStance,
}
const _: () = assert!(core::mem::size_of::<CompileContext<'static>>() <= 64);

impl<'a> CompileContext<'a> {
    pub const fn is_probe_bypass_armed(&self) -> bool {
        self.active_probe_sig == 0 && self.exec.probe_mask == 0
    }
    pub const fn is_lazy(&self) -> bool {
        matches!(self.mode, ExecutionMode::Lazy)
    }
    pub const fn allows_recompile(&self, frame_count: u16, accum_count: u16) -> bool {
        match self.stance {
            CompileStance::Default => {
                frame_count < self.recompile_limits.0 && accum_count < self.recompile_limits.1
            }
            CompileStance::StaticOnly
            | CompileStance::NoRecompile
            | CompileStance::ForceEager => false,
        }
    }
}
