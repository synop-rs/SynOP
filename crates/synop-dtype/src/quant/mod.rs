//! Quantization specifications, block codecs, microscaling, weight-only formats, and golden oracle (`006`–`009`).

pub mod custom;
pub mod extended_llm;
pub mod gguf;
pub mod microscaling;
pub mod spec;
pub mod weight_only;

#[cfg(any(test, feature = "std"))]
pub use custom::{CustomQuantEntry, CustomQuantRegistry};

pub use extended_llm::{
    decode_fp4_e2m1_x2, encode_fp4_e2m1_x2, BnbFp4Codec, GgufIq1SCodec, GgufIq3XxsCodec,
    GgufIq4XsCodec, GgufQ2KCodec, GgufQ3KCodec, GgufQ4_1Codec, HqqInt2Codec, HqqInt4Codec,
};

pub use gguf::{
    GgufBlockCodec, GgufCodecError, GgufIq2XxsBlock, GgufIq4NlBlock, GgufQ4KBlock, GgufQ4_0Block,
    GgufQ5KBlock, GgufQ6KBlock, GgufQ8_0Block, GgufScaleUnpacker,
};
pub use microscaling::{
    MicroscalingBlockView, MicroscalingError, Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec,
    Mxfp8E4M3Codec, Mxfp8E5M2Codec, Nvfp4TwoLevelCodec, PackedSubByteCodec,
};
pub use spec::{
    AmaxComputeAlgo, BlockAlignmentGuard, DelayedAmaxCalculator, QuantBlockSpec, QuantScheme,
    QuantSpecError, ScaleGranularity, ScaleStorageMode, SliceAlignmentVerdict, SliceFallbackPolicy,
};
pub use weight_only::{
    AwqInt4Codec, BitNet158Codec, GptqInt4Codec, Nf4DoubleQuantCodec, QuantBlockRegistry,
    QuantCodecError, QuantCodecPair, QuantizedDotF32,
};
