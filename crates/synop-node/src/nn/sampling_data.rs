use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, Activation, AdaptiveAvgPool2d, AelifNeuron, AelifSpikingBlock,
    AffinityKind, AlifNeuron, AttentionMaskMode, AttentionProjectionKind,
    AttentionResidualConnection, AuxLossFreeBiasState, AvgPool2d, AvgPoolCompressor, Batch,
    BatchNorm1d, BatchNorm2d, BatchPrefetchIter, BirkhoffProjector, BitPackedSpikeLinear,
    ConditionedDiTBlock, ConditionedDiTConfig, ContinuousActionHead, Conv1d, Conv2d, Conv3d,
    ConvTranspose2d, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DataLoader,
    DataLoaderCursor, Dataset, DeformConv2d, DiffusionStepOptions, DiscreteDiffusionScheduler,
    DiscreteNoiseSchedule, DraftContext, DraftProposal, DrafterKind, DropPath, Dropout,
    Dropout2d, DynamicChunkRouter, Embedding, EngramConfig, EngramMemoryBlock, EpropLinear,
    EquivariantTpLayer, ExecMode, Flatten, FlowChurnConfig, Fno2dBlock, ForwardCtx,
    FpsL2KMeansCompressor, GatV2Conv, GatedResidualConnection, GcnConv, GinConv, GlobalGraphPool,
    GraphBatch, GraphSageConv, GraphTransformerGpsBlock, GroupNorm, GruCell, HNetBlock,
    HNetConfig, HNetRaggedBackbone, HardwareAwareConfidenceScheduler, HeavyKvCompressor,
    HybridSequenceBlock, HyperConnection, IdentityCompressor, IdentityProjector,
    InputInjectionMode, InstanceNorm2d, IzhikevichNeuron, KvCache, KvSequenceCompressor,
    LatentBottleneckProjector, LayerKvCache, LayerNorm, LifNeuron, Linear, LinearAttention,
    LinearAttentionConfig, LinearAttentionVariant, LlamaBlock, LlamaConfig, LlamaForCausalLM,
    LoopedTransformerBlock, LoopedTransformerConfig, LstmCell, LutTokenCanonicalizer,
    ManifoldHyperConnection, MaxPool2d, MemoryTableResidency, Module, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry,
    MoeTokenProjector, MpnnEdgeConv, MtpDepthHead, MtpModuleChain, MultiHeadAttention,
    MultiHeadNgramHasher, NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind,
    NoopParamOverlay, PORT_AUX_KL_LOSS, PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK,
    PORT_SELECTED_TOPK, PReLU, Pad2d, ParamOverlay, PixelShuffle, PixelUnshuffle, PlifNeuron,
    PortCrossFusionBlock, PortModule, PositionEncodingKind, PredictionType, QuantizedLinearQ4_0,
    QuantizedLlamaBlock, QuantizedLlamaForCausalLM, RGcnConv, RandomSampler,
    RaonHelmertRadialProjector, RemaskPolicy, ResidualBlock, ResidualConnection,
    ResidualStreamState, RmsNorm, RoutingSelection, RunningNormStats, Sampler, SequenceMixer,
    SequenceMixerKind, Sequential, SequentialSampler, SharedExpertBranch, SinkhornKnoppProjector,
    SoftmaxPoolCompressor, SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant,
    SpectralConv1d, SpectralConv2d, SpeculativeDrafter, SpikformerBlock, SpikformerConfig,
    SplitMix64, SsmBlock, StandardResidual, StaticVerificationScheduler, StdpSynapse,
    SubmanifoldSparseConv3d, SwiGluExpert, SwiGluExpertBank, TensorDataset, TensorPacket,
    TiDarDualStepOutcome, TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy,
    TttLinearBlock, UnaryModule, UnaryPortAdapter, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeBlock, UniversalMoeConfig, UniversalMoeRouter, UnmaskStepOutcome, Upsample2d,
    VarianceType, VerificationLengthScheduler, WeightedRandomSampler,
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
    sparse_attn_forward,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

#[napi]
pub struct NativeMtpDepthHead {
    inner: MtpDepthHead,
}

#[napi]
impl NativeMtpDepthHead {
    #[napi(constructor)]
    pub fn new(d_model: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpDepthHead::new(&ctx, d_model as usize, seed.map_or(42u64, |b| b.get_u64().1))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn step(&self, h_prev: &NativeTensor, tok_emb: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .step(
                    &ctx,
                    h_prev.tensor_ref()?,
                    tok_emb.tensor_ref()?,
                    "",
                    &NoopParamOverlay,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHardwareAwareConfidenceScheduler {
    inner: HardwareAwareConfidenceScheduler,
}

#[napi]
impl NativeHardwareAwareConfidenceScheduler {
    #[napi(constructor)]
    pub fn new(
        min_len: Option<u32>,
        max_len: Option<u32>,
        survival_stop_threshold: Option<f64>,
    ) -> Self {
        Self {
            inner: HardwareAwareConfidenceScheduler {
                min_len: min_len.unwrap_or(1) as usize,
                max_len: max_len.unwrap_or(16) as usize,
                survival_stop_threshold: survival_stop_threshold.unwrap_or(0.25) as f32,
                ..HardwareAwareConfidenceScheduler::default()
            },
        }
    }

    #[napi]
    pub fn should_stop_drafting(&self, step_confidences: Float32Array) -> bool {
        self.inner.should_stop_drafting(step_confidences.as_ref())
    }

    #[napi]
    pub fn choose_verify_length(&self, step_confidences: Float32Array) -> u32 {
        self.inner.choose_verify_length(step_confidences.as_ref()) as u32
    }
}

#[napi]
pub struct NativeNoiseInjectionConfig {
    inner: NoiseInjectionConfig,
}

#[napi]
impl NativeNoiseInjectionConfig {
    #[napi(constructor)]
    pub fn new(noise_offset: Option<f64>, input_perturbation: Option<f64>) -> Self {
        Self {
            inner: NoiseInjectionConfig {
                noise_offset: noise_offset.unwrap_or(0.0) as f32,
                input_perturbation: input_perturbation.unwrap_or(0.0) as f32,
            },
        }
    }

    #[napi(getter)]
    pub fn noise_offset(&self) -> f64 {
        self.inner.noise_offset as f64
    }

    #[napi(getter)]
    pub fn input_perturbation(&self) -> f64 {
        self.inner.input_perturbation as f64
    }
}

#[napi]
pub struct NativeFlowChurnConfig {
    inner: FlowChurnConfig,
}

#[napi]
impl NativeFlowChurnConfig {
    #[napi(constructor)]
    pub fn new(
        s_churn: Option<f64>,
        s_tmin: Option<f64>,
        s_tmax: Option<f64>,
        s_noise: Option<f64>,
    ) -> Self {
        Self {
            inner: FlowChurnConfig {
                s_churn: s_churn.unwrap_or(0.0) as f32,
                s_tmin: s_tmin.unwrap_or(0.0) as f32,
                s_tmax: s_tmax.map_or(f32::INFINITY, |v| v as f32),
                s_noise: s_noise.unwrap_or(1.0) as f32,
            },
        }
    }

    #[napi(getter)]
    pub fn s_churn(&self) -> f64 {
        self.inner.s_churn as f64
    }

    #[napi(getter)]
    pub fn s_tmin(&self) -> f64 {
        self.inner.s_tmin as f64
    }

    #[napi(getter)]
    pub fn s_tmax(&self) -> f64 {
        self.inner.s_tmax as f64
    }

    #[napi(getter)]
    pub fn s_noise(&self) -> f64 {
        self.inner.s_noise as f64
    }
}

#[napi]
pub struct NativeDiffusionStepOptions {
    inner: DiffusionStepOptions,
}

#[napi]
impl NativeDiffusionStepOptions {
    #[napi(constructor)]
    pub fn new(
        prediction_type: Option<String>,
        variance_type: Option<String>,
        clip_sample: Option<f64>,
        dynamic_thresholding_ratio: Option<f64>,
        num_inference_steps: Option<u32>,
    ) -> Result<Self> {
        let pt = match prediction_type
            .as_deref()
            .unwrap_or("epsilon")
            .to_ascii_lowercase()
            .as_str()
        {
            "epsilon" => PredictionType::Epsilon,
            "sample" => PredictionType::Sample,
            "v_prediction" | "v" => PredictionType::VPrediction,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown PredictionType '{other}'"),
                ))
            }
        };
        let vt = match variance_type
            .as_deref()
            .unwrap_or("fixed_small")
            .to_ascii_lowercase()
            .as_str()
        {
            "fixed_small" => VarianceType::FixedSmall,
            "fixed_large" => VarianceType::FixedLarge,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown VarianceType '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: DiffusionStepOptions {
                prediction_type: pt,
                variance_type: vt,
                clip_sample: clip_sample.map(|v| v as f32),
                dynamic_thresholding_ratio: dynamic_thresholding_ratio.map(|v| v as f32),
                flow_churn: FlowChurnConfig::default(),
                num_inference_steps: num_inference_steps.unwrap_or(50) as usize,
            },
        })
    }

    #[napi(getter)]
    pub fn prediction_type(&self) -> String {
        format!("{:?}", self.inner.prediction_type)
    }

    #[napi(getter)]
    pub fn variance_type(&self) -> String {
        format!("{:?}", self.inner.variance_type)
    }

    #[napi(getter)]
    pub fn num_inference_steps(&self) -> u32 {
        self.inner.num_inference_steps as u32
    }
}

#[napi(object)]
pub struct DatasetSample {
    pub features: Float32Array,
    pub targets: Float32Array,
}

#[napi]
pub struct NativeTensorDataset {
    inner: Arc<TensorDataset>,
}

#[napi]
impl NativeTensorDataset {
    #[napi(constructor)]
    pub fn new(
        features: Float32Array,
        targets: Float32Array,
        feat_dim: u32,
        tgt_dim: u32,
    ) -> Result<Self> {
        let fd = feat_dim as usize;
        let td = tgt_dim as usize;
        let f_vec = features.as_ref().to_vec();
        let t_vec = targets.as_ref().to_vec();
        if fd == 0 || td == 0 || f_vec.len() % fd != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "invalid TensorDataset dimensions",
            ));
        }
        let n = f_vec.len() / fd;
        if t_vec.len() != n * td {
            return Err(Error::new(Status::InvalidArg, "targets length mismatch"));
        }
        Ok(Self {
            inner: Arc::new(TensorDataset::new(f_vec, t_vec, fd, td)),
        })
    }

    #[napi(getter)]
    pub fn len(&self) -> u32 {
        self.inner.len() as u32
    }

    #[napi(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    #[napi]
    pub fn get(&self, index: u32) -> Result<DatasetSample> {
        let idx = index as usize;
        if idx >= self.inner.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "dataset index out of range",
            ));
        }
        let (f, t) = self.inner.get(idx);
        Ok(DatasetSample {
            features: Float32Array::new(f),
            targets: Float32Array::new(t),
        })
    }
}

#[napi(object)]
pub struct DataLoaderBatchInfo {
    pub batch_idx: u32,
    pub batch_size: u32,
    pub features: Float32Array,
    pub targets: Float32Array,
}

#[napi]
pub struct NativeDataLoader {
    inner: DataLoader,
}

#[napi]
impl NativeDataLoader {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dataset: &NativeTensorDataset,
        batch_size: u32,
        sampler: Option<String>,
        seed: Option<BigInt>,
        weights: Option<Vec<f64>>,
        num_samples: Option<u32>,
        drop_last: Option<bool>,
        prefetch_factor: Option<u32>,
    ) -> Result<Self> {
        let s = seed.map_or(42u64, |b| b.get_u64().1);
        let samp: Arc<dyn Sampler> = match sampler
            .as_deref()
            .unwrap_or("sequential")
            .to_ascii_lowercase()
            .as_str()
        {
            "sequential" => Arc::new(SequentialSampler),
            "random" | "shuffle" => Arc::new(RandomSampler { seed: s }),
            "weighted" => {
                let w = weights.ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "weights must be provided for sampler='weighted'",
                    )
                })?;
                let ns = num_samples.map_or(w.len(), |v| v as usize);
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed: s,
                })
            }
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown sampler '{other}' (expected sequential/random/weighted)"),
                ))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&dataset.inner) as Arc<dyn Dataset>;
        Ok(Self {
            inner: DataLoader::new(
                ds,
                samp,
                batch_size as usize,
                drop_last.unwrap_or(false),
                prefetch_factor.unwrap_or(2) as usize,
            ),
        })
    }

    #[napi]
    pub fn collect_epoch(
        &self,
        epoch: Option<u32>,
        start_batch_idx: Option<u32>,
    ) -> Vec<DataLoaderBatchInfo> {
        let iter = self.inner.iter_from(DataLoaderCursor {
            epoch: epoch.unwrap_or(0) as usize,
            next_batch_idx: start_batch_idx.unwrap_or(0) as usize,
        });
        let mut out = Vec::new();
        for b in iter {
            out.push(DataLoaderBatchInfo {
                batch_idx: b.batch_idx as u32,
                batch_size: b.batch_size as u32,
                features: Float32Array::new(b.features),
                targets: Float32Array::new(b.targets),
            });
        }
        out
    }
}

// ============================================================================
// NN Utility Functions & Complete 188-Symbol Compile-Time Parity Catalog
// ============================================================================

#[napi]
pub fn nn_join_param_path(prefix: String, name: String) -> String {
    rust_join_param_path(&prefix, &name)
}

#[napi(object)]
pub struct NnEnumCatalog {
    pub exported_symbol_count: u32,
    pub exec_modes: Vec<String>,
    pub drafter_kinds: Vec<String>,
    pub sparse_attention_variants: Vec<String>,
    pub token_drop_policies: Vec<String>,
    pub ports: Vec<String>,
}

/// Enumerates NN mode/schedule/variant enums & port constants with a compile-time witness
/// covering ALL 188 `pub use` symbols of `synop_nn`.
#[napi]
#[allow(clippy::type_complexity)]
pub fn nn_enum_catalog() -> NnEnumCatalog {
    let _fn_const_witness = (
        rust_build_helmert_basis,
        rust_join_param_path,
        sparse_attn_forward,
        PORT_AUX_KL_LOSS,
        PORT_LOOKAHEAD_HIDDEN,
        PORT_PRECOMPUTED_TOPK,
        PORT_SELECTED_TOPK,
    );
    let _type_witness: Option<(
        (
            AttentionResidualConnection,
            &'static dyn BirkhoffProjector,
            GatedResidualConnection,
            HyperConnection,
            ManifoldHyperConnection,
            RaonHelmertRadialProjector,
            &'static dyn ResidualConnection,
            ResidualStreamState,
            SinkhornKnoppProjector,
            StandardResidual,
        ),
        (
            Batch,
            BatchPrefetchIter,
            DataLoader,
            DataLoaderCursor,
            &'static dyn Dataset,
            RandomSampler,
            &'static dyn Sampler,
            SequentialSampler,
            TensorDataset,
            WeightedRandomSampler,
        ),
        (
            ConditionedDiTBlock,
            ConditionedDiTConfig,
            DiffusionStepOptions,
            FlowChurnConfig,
            NoiseFlowScheduler,
            NoiseInjectionConfig,
            NoiseScheduleKind,
            PredictionType,
            VarianceType,
        ),
        (
            DiscreteDiffusionScheduler,
            DiscreteNoiseSchedule,
            RemaskPolicy,
            TiDarDualStepOutcome,
            TiDarJointLossReport,
            UnmaskStepOutcome,
            GcnConv,
            GruCell,
            LifNeuron,
            MoeExpert,
            MoeLayer,
            MultiHeadAttention,
        ),
        (
            EngramConfig,
            EngramMemoryBlock,
            LutTokenCanonicalizer,
            MemoryTableResidency,
            MultiHeadNgramHasher,
            &'static dyn TokenCanonicalizer,
            GatV2Conv,
            GinConv,
            GlobalGraphPool,
            GraphBatch,
            GraphSageConv,
            GraphTransformerGpsBlock,
            MpnnEdgeConv,
            RGcnConv,
        ),
        (
            DynamicChunkRouter,
            HNetBlock,
            HNetConfig,
            HNetRaggedBackbone,
            KvCache,
            LayerKvCache,
            Embedding,
            Linear,
            RmsNorm,
            SplitMix64,
        ),
        (
            HybridSequenceBlock,
            LinearAttention,
            LinearAttentionConfig,
            LinearAttentionVariant,
            &'static dyn SequenceMixer,
            SequenceMixerKind,
            LlamaBlock,
            LlamaConfig,
            LlamaForCausalLM,
            InputInjectionMode,
            LoopedTransformerBlock,
            LoopedTransformerConfig,
        ),
        (
            Activation,
            Dropout,
            ExecMode,
            Flatten,
            ForwardCtx,
            &'static dyn Module,
            NoopParamOverlay,
            PReLU,
            &'static dyn ParamOverlay,
            PortCrossFusionBlock,
            &'static dyn PortModule,
            ResidualBlock,
            Sequential,
            TensorPacket,
            &'static dyn UnaryModule,
            UnaryPortAdapter,
        ),
        (
            AffinityKind,
            AuxLossFreeBiasState,
            IdentityProjector,
            LatentBottleneckProjector,
            MoeBalancePolicy,
            MoeDispatchPolicy,
            MoeRoutingPlan,
            MoeRoutingTelemetry,
            &'static dyn MoeTokenProjector,
            RoutingSelection,
            SharedExpertBranch,
            SwiGluExpert,
            SwiGluExpertBank,
            TokenDropPolicy,
            UniversalMoeBlock,
            UniversalMoeConfig,
            UniversalMoeRouter,
        ),
        (
            QuantizedLinearQ4_0,
            QuantizedLlamaBlock,
            QuantizedLlamaForCausalLM,
            Fno2dBlock,
            SpectralConv2d,
            TttLinearBlock,
            AelifNeuron,
            AelifSpikingBlock,
            AlifNeuron,
            BitPackedSpikeLinear,
            EpropLinear,
            IzhikevichNeuron,
            PlifNeuron,
            SpikformerBlock,
            SpikformerConfig,
            StdpSynapse,
        ),
        (
            AvgPoolCompressor,
            FpsL2KMeansCompressor,
            HeavyKvCompressor,
            IdentityCompressor,
            &'static dyn KvSequenceCompressor,
            SoftmaxPoolCompressor,
            SparseAttentionBlock,
            SparseAttentionConfig,
            SparseAttentionVariant,
            Conv3d,
            ConvTranspose2d,
            DeformConv2d,
            EquivariantTpLayer,
            LstmCell,
            SpectralConv1d,
            SsmBlock,
            SubmanifoldSparseConv3d,
        ),
        (
            DFlashBlockDiffusionDrafter,
            DSparkConfidenceDrafter,
            DraftContext,
            DraftProposal,
            DrafterKind,
            HardwareAwareConfidenceScheduler,
            MtpDepthHead,
            MtpModuleChain,
            &'static dyn SpeculativeDrafter,
            StaticVerificationScheduler,
            &'static dyn VerificationLengthScheduler,
            AttentionMaskMode,
            AttentionProjectionKind,
            PositionEncodingKind,
            UniversalAttention,
            UniversalAttentionConfig,
        ),
        (
            BatchNorm1d,
            DropPath,
            Dropout2d,
            InstanceNorm2d,
            Pad2d,
            PixelShuffle,
            PixelUnshuffle,
            Upsample2d,
            AdaptiveAvgPool2d,
            AvgPool2d,
            BatchNorm2d,
            Conv1d,
            Conv2d,
            GroupNorm,
            LayerNorm,
            MaxPool2d,
            RunningNormStats,
            ActionConditionedDynamics,
            ActionConditionedDynamicsConfig,
            ActionHeadMode,
            ActionSafetyConfig,
            ContinuousActionHead,
        ),
    )> = None;

    NnEnumCatalog {
        exported_symbol_count: 188,
        exec_modes: vec![
            format!("{:?}", ExecMode::Train),
            format!("{:?}", ExecMode::Eval),
        ],
        drafter_kinds: vec![
            format!("{:?}", DrafterKind::MtpChain),
            format!("{:?}", DrafterKind::DFlashBlockDiffusion),
            format!("{:?}", DrafterKind::DSparkConfidence),
        ],
        sparse_attention_variants: vec![
            format!("{:?}", SparseAttentionVariant::Msa2),
            format!("{:?}", SparseAttentionVariant::Dsa),
            format!("{:?}", SparseAttentionVariant::Csa),
            format!("{:?}", SparseAttentionVariant::Hca),
            format!("{:?}", SparseAttentionVariant::Qsa),
            format!("{:?}", SparseAttentionVariant::GatedMla),
        ],
        token_drop_policies: vec![
            format!("{:?}", TokenDropPolicy::FirstCome),
            format!("{:?}", TokenDropPolicy::HighestProb),
        ],
        ports: vec![
            PORT_AUX_KL_LOSS.to_string(),
            PORT_LOOKAHEAD_HIDDEN.to_string(),
            PORT_PRECOMPUTED_TOPK.to_string(),
            PORT_SELECTED_TOPK.to_string(),
        ],
    }
}
