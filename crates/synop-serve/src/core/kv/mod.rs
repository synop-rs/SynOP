//! Class 162 — `crates/synop-serve/src/core/kv.rs`:
//! Real CPU/GPU `DenseTensor`-backed `PagedKvPool`, `KvBlockTable` (`PagedKvBlockTable`),
//! `KvCacheManager`, RAII `PageLeaseGuard` (`dma_pin_cnt` seal), 64B Pure C99 POD
//! `SeqLayerReady`, 48B `KvBlockQuantDesc`, and 32B `KvRewindReceipt`.

mod manager;
mod pool;
mod types;

pub use manager::{KvBlockTable, KvCacheManager, PagedKvBlockTable};
pub use pool::{PageLeaseGuard, PagedBlockLease, PagedKvPool};
pub use types::{
    KvBlockQuantDesc, KvPageEntry, KvQuantKind, KvRewindReceipt, PageLeaseKind, PagedBlockId,
    SeqLayerReady,
};

#[cfg(test)]
mod turboquant_kv_tests {
    use super::*;

    #[test]
    fn turboquant_kv_block_desc_compression_and_fingerprint_isolation() {
        assert_eq!(core::mem::size_of::<KvBlockQuantDesc>(), 48);
        let dense_f32 = KvBlockQuantDesc::dense_f32(16, 8, 128, 32).unwrap();
        let tq3 = KvBlockQuantDesc::turboquant_3bit(16, 8, 128, 32).unwrap();
        let tq4 = KvBlockQuantDesc::turboquant_4bit(16, 8, 128, 32).unwrap();

        assert!(tq3.is_turboquant());
        assert!(tq4.is_turboquant());
        assert!(!dense_f32.is_turboquant());

        // Dense F32: 16 * 8 * 128 * 4 * 2 = 131,072 bytes (FP16 would be 65,536 bytes).
        // TQ3: per head K=(48+8)=56B, V=(48+4)=52B -> 16 * 8 * 108 = 13,824 bytes (~4.74x vs FP16, ~9.48x vs F32).
        // TQ4: per head K=(64+8)=72B, V=(64+4)=68B -> 16 * 8 * 140 = 17,920 bytes (~3.66x vs FP16, ~7.31x vs F32).
        assert_eq!(tq3.block_bytes, 13_824);
        assert_eq!(tq4.block_bytes, 17_920);
        assert!(dense_f32.block_bytes / tq3.block_bytes >= 9);
        assert!(dense_f32.block_bytes / tq4.block_bytes >= 7);

        // Distinct quant_fingerprint prevents cross-precision PrefixRadixCache poisoning.
        assert_ne!(dense_f32.quant_fingerprint(), tq3.quant_fingerprint());
        assert_ne!(dense_f32.quant_fingerprint(), tq4.quant_fingerprint());
        assert_ne!(tq3.quant_fingerprint(), tq4.quant_fingerprint());

        // Non-power-of-two head_dim must be rejected cleanly.
        assert!(KvBlockQuantDesc::turboquant_3bit(16, 8, 96, 32).is_err());
    }

    #[test]
    fn kv_block_desc_resolves_dtype_against_hardware_profile() {
        use synop_dist::{DTypeFallbackPolicy, RuntimeSystemProfile};
        use synop_dtype::ScalarDType;

        let mut fp8_kv = KvBlockQuantDesc::dense_f32(16, 8, 128, 32).unwrap();
        fp8_kv.quant_kind = KvQuantKind::Fp8E4M3Fn;

        let ampere = RuntimeSystemProfile::from_cuda(8, 0, (12, 4), (2, 24));
        let rep = fp8_kv
            .resolve_dtype_for_profile(&ampere, DTypeFallbackPolicy::AutoFallback)
            .unwrap();
        assert!(rep.was_fallback);
        assert_eq!(rep.resolved_compute, ScalarDType::BF16);

        let hopper = RuntimeSystemProfile::from_cuda(9, 0, (12, 8), (2, 27));
        let rep_ok = fp8_kv
            .resolve_dtype_for_profile(&hopper, DTypeFallbackPolicy::StrictError)
            .unwrap();
        assert!(!rep_ok.was_fallback);
        assert_eq!(rep_ok.resolved_compute, ScalarDType::F8E4M3);
    }
}
