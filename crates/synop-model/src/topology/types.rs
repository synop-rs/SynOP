use core::fmt;
use core::num::{NonZeroU16, NonZeroU32};

use synop_compute::{ComputeError, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};

// ============================================================================
// Unified Error Type
// ============================================================================

#[derive(Debug, Clone)]
pub enum ModelError {
    InvalidArgument(&'static str),
    InvalidArgumentDetail(String),
    DuplicateNetRole(NetRole),
    UnknownNetRole(NetRole),
    TopologyCycle { remaining_roles: Vec<NetRole> },
    UnknownParamPath(String),
    UnknownParamPathId(ParamPathId),
    MissingCapability { required: ModelRoleCapabilities, actual: ModelRoleCapabilities },
    IncompleteWeightBinding { expected: usize, actual: usize },
    ReadOnlyWeightBank,
    AliasGroupMismatch { group: AliasGroupId, detail: String },
    ManifestValidationFailed(String),
    StateSlotMismatch(&'static str),
    ForkBranchLimitExceeded { limit: usize },
    EpochMismatch { expected: u64, actual: u64 },
    GradContractViolation { path: String, detail: String },
    Fp32CoordPinViolation { path: String, format: StorageFormat },
    AdapterLimitExceeded { limit: usize },
    UnknownAdapter(u32),
    MissingModalityCodec(u8),
    MissingModalityBridge(u8),
    Compute(String),
    Io(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "ModelError::InvalidArgument: {s}"),
            Self::InvalidArgumentDetail(s) => write!(f, "ModelError::InvalidArgument: {s}"),
            Self::DuplicateNetRole(r) => write!(f, "ModelError::DuplicateNetRole({r})"),
            Self::UnknownNetRole(r) => write!(f, "ModelError::UnknownNetRole({r})"),
            Self::TopologyCycle { remaining_roles } => {
                write!(f, "ModelError::TopologyCycle(remaining={remaining_roles:?})")
            }
            Self::UnknownParamPath(p) => write!(f, "ModelError::UnknownParamPath({p})"),
            Self::UnknownParamPathId(id) => write!(f, "ModelError::UnknownParamPathId({id:?})"),
            Self::MissingCapability { required, actual } => write!(
                f,
                "ModelError::MissingCapability(req=0x{:08x}, actual=0x{:08x})",
                required.0, actual.0
            ),
            Self::IncompleteWeightBinding { expected, actual } => write!(
                f,
                "ModelError::IncompleteWeightBinding(expected={expected}, actual={actual})"
            ),
            Self::ReadOnlyWeightBank => write!(f, "ModelError::ReadOnlyWeightBank"),
            Self::AliasGroupMismatch { group, detail } => {
                write!(f, "ModelError::AliasGroupMismatch(group={group:?}, {detail})")
            }
            Self::ManifestValidationFailed(s) => {
                write!(f, "ModelError::ManifestValidationFailed({s})")
            }
            Self::StateSlotMismatch(s) => write!(f, "ModelError::StateSlotMismatch({s})"),
            Self::ForkBranchLimitExceeded { limit } => {
                write!(f, "ModelError::ForkBranchLimitExceeded(limit={limit})")
            }
            Self::EpochMismatch { expected, actual } => {
                write!(f, "ModelError::EpochMismatch(expected={expected}, actual={actual})")
            }
            Self::GradContractViolation { path, detail } => {
                write!(f, "ModelError::GradContractViolation({path}: {detail})")
            }
            Self::Fp32CoordPinViolation { path, format } => {
                write!(f, "ModelError::Fp32CoordPinViolation({path} requires F32, got {format:?})")
            }
            Self::AdapterLimitExceeded { limit } => {
                write!(f, "ModelError::AdapterLimitExceeded(limit={limit})")
            }
            Self::UnknownAdapter(id) => write!(f, "ModelError::UnknownAdapter({id})"),
            Self::MissingModalityCodec(k) => write!(f, "ModelError::MissingModalityCodec({k})"),
            Self::MissingModalityBridge(k) => write!(f, "ModelError::MissingModalityBridge({k})"),
            Self::Compute(s) => write!(f, "ModelError::Compute({s})"),
            Self::Io(s) => write!(f, "ModelError::Io({s})"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<ComputeError> for ModelError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(format!("{e:?}"))
    }
}

pub type ModelResult<T> = Result<T, ModelError>;

#[inline]
pub(crate) fn tensor_shape_i64(t: &DenseTensor) -> Vec<i64> {
    t.dims()[..t.rank()].iter().map(|&d| d as i64).collect()
}

// ============================================================================
// Compact Identifier & Capability Value Types
// ============================================================================

/// 2B `NonZeroU16` subnet role identifier (`Option<NetRole>` == 2B via NPO).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NetRole(NonZeroU16);

impl NetRole {
    const fn const_new(raw: u16) -> Self {
        match NonZeroU16::new(raw) {
            Some(v) => Self(v),
            None => Self(NonZeroU16::MIN),
        }
    }

    pub const BACKBONE: Self = Self::const_new(1);
    pub const VISION_ENCODER: Self = Self::const_new(2);
    pub const AUDIO_ENCODER: Self = Self::const_new(3);
    pub const POINT_CLOUD_ENCODER: Self = Self::const_new(4);
    pub const MOLECULAR_ENCODER: Self = Self::const_new(5);
    pub const SPIKE_ENCODER: Self = Self::const_new(6);
    pub const PROJECTOR: Self = Self::const_new(7);
    pub const LM_HEAD: Self = Self::const_new(8);
    pub const DRAFT: Self = Self::const_new(9);
    pub const POLICY: Self = Self::const_new(10);
    pub const REF_POLICY: Self = Self::const_new(11);
    pub const CRITIC: Self = Self::const_new(12);
    pub const REWARD_HEAD: Self = Self::const_new(13);
    pub const VAE_ENCODER: Self = Self::const_new(14);
    pub const VAE_DECODER: Self = Self::const_new(15);
    pub const DIFFUSION_UNET: Self = Self::const_new(16);
    // Universal HF (Language / Multilingual / Enc-Dec / Diffusion-Flow / World / Physical AI) roles:
    pub const TEXT_ENCODER: Self = Self::const_new(17);
    pub const CROSS_ATTN_DECODER: Self = Self::const_new(18);
    pub const EMBEDDING: Self = Self::const_new(19);
    pub const DYNAMICS_MODEL: Self = Self::const_new(20);
    pub const WORLD_DECODER: Self = Self::const_new(21);
    pub const NOISE_PREDICTOR: Self = Self::const_new(22);
    pub const FLOW_VELOCITY_NET: Self = Self::const_new(23);
    pub const PROPRIO_ENCODER: Self = Self::const_new(24);
    pub const TACTILE_ENCODER: Self = Self::const_new(25);
    pub const ACTION_EXPERT: Self = Self::const_new(26);
    pub const ACTION_HEAD: Self = Self::const_new(27);
    pub const PHYSICS_OPERATOR: Self = Self::const_new(28);
    pub const CUSTOM_BASE: u16 = 0x8000;

    pub const fn new(raw: u16) -> Option<Self> {
        match NonZeroU16::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn custom(offset: u16) -> Option<Self> {
        match Self::CUSTOM_BASE.checked_add(offset) {
            Some(v) => Self::new(v),
            None => None,
        }
    }

    pub const fn raw(self) -> u16 {
        self.0.get()
    }

    pub const fn is_custom(self) -> bool {
        self.0.get() >= Self::CUSTOM_BASE
    }

    pub fn canonical_prefix(self) -> String {
        match self {
            Self::BACKBONE => "backbone".to_string(),
            Self::VISION_ENCODER => "vision_encoder".to_string(),
            Self::AUDIO_ENCODER => "audio_encoder".to_string(),
            Self::POINT_CLOUD_ENCODER => "point_cloud_encoder".to_string(),
            Self::MOLECULAR_ENCODER => "molecular_encoder".to_string(),
            Self::SPIKE_ENCODER => "spike_encoder".to_string(),
            Self::PROJECTOR => "projector".to_string(),
            Self::LM_HEAD => "lm_head".to_string(),
            Self::DRAFT => "draft".to_string(),
            Self::POLICY => "policy".to_string(),
            Self::REF_POLICY => "ref_policy".to_string(),
            Self::CRITIC => "critic".to_string(),
            Self::REWARD_HEAD => "reward_head".to_string(),
            Self::VAE_ENCODER => "vae_encoder".to_string(),
            Self::VAE_DECODER => "vae_decoder".to_string(),
            Self::DIFFUSION_UNET => "diffusion_unet".to_string(),
            Self::TEXT_ENCODER => "text_encoder".to_string(),
            Self::CROSS_ATTN_DECODER => "cross_attn_decoder".to_string(),
            Self::EMBEDDING => "embedding".to_string(),
            Self::DYNAMICS_MODEL => "dynamics_model".to_string(),
            Self::WORLD_DECODER => "world_decoder".to_string(),
            Self::NOISE_PREDICTOR => "noise_predictor".to_string(),
            Self::FLOW_VELOCITY_NET => "flow_velocity_net".to_string(),
            Self::PROPRIO_ENCODER => "proprio_encoder".to_string(),
            Self::TACTILE_ENCODER => "tactile_encoder".to_string(),
            Self::ACTION_EXPERT => "action_expert".to_string(),
            Self::ACTION_HEAD => "action_head".to_string(),
            Self::PHYSICS_OPERATOR => "physics_operator".to_string(),
            other => format!("role_{}", other.raw()),
        }
    }
}

impl fmt::Display for NetRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_prefix())
    }
}

/// 1B architecture family tag covering all HF, World Model, and Physical AI paradigms.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArchFamily {
    DecoderOnlyLlm = 0,
    EncoderDecoder = 1,
    HybridSsmAttention = 2,
    MixtureOfExperts = 3,
    VisionTransformer = 4,
    MultimodalVlm = 5,
    DiffusionFlow = 6,
    GeometricEquivariant3d = 7,
    SpikingNeuralNet = 8,
    CustomDag = 9,
    WorldModel = 10,
    PhysicalVlaPolicy = 11,
    NeuralOperatorPde = 12,
    AudioSpeech = 13,
    EmbeddingReranker = 14,
}

/// 4B role capability bitflags.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ModelRoleCapabilities(pub u32);

impl ModelRoleCapabilities {
    pub const NONE: Self = Self(0);
    pub const CAUSAL_LM: Self = Self(1 << 0);
    pub const KV_CACHE: Self = Self(1 << 1);
    pub const SSM_STATEFUL: Self = Self(1 << 2);
    pub const VISION_INPUT: Self = Self(1 << 3);
    pub const AUDIO_INPUT: Self = Self(1 << 4);
    pub const GEOMETRIC_3D: Self = Self(1 << 5);
    pub const SPIKING_STATE: Self = Self(1 << 6);
    pub const SPECULATIVE_DRAFT: Self = Self(1 << 7);
    pub const MULTI_LORA: Self = Self(1 << 8);
    pub const ENCODER_ONLY: Self = Self(1 << 9);
    pub const ENCODER_DECODER: Self = Self(1 << 10);
    pub const MULTILINGUAL: Self = Self(1 << 11);
    pub const DIFFUSION_FLOW: Self = Self(1 << 12);
    pub const WORLD_ROLLOUT: Self = Self(1 << 13);
    pub const PHYSICAL_CONTROL: Self = Self(1 << 14);
    pub const ACTION_CHUNKING: Self = Self(1 << 15);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, req: Self) -> bool {
        (self.0 & req.0) == req.0
    }
}

/// 4B `NonZeroU32` dense parameter path identifier (`dense_index() == raw - 1`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamPathId(NonZeroU32);

impl ParamPathId {
    pub const fn from_dense_index(idx: usize) -> Option<Self> {
        if idx >= (u32::MAX as usize) {
            return None;
        }
        match NonZeroU32::new((idx as u32) + 1) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn raw(self) -> u32 {
        self.0.get()
    }

    pub const fn dense_index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// 4B `NonZeroU32` weight-tying alias group identifier.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AliasGroupId(NonZeroU32);

impl AliasGroupId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn raw(self) -> u32 {
        self.0.get()
    }
}

/// Class 155 `ModelConfig`: `#[repr(C)]` Rust Layout Lock, **EXACT 64B (1x cache line)**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelConfig {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub max_position_embeddings: u32,
    pub num_experts: u16,
    pub num_experts_per_tok: u16,
    pub ssm_state_size: u16,
    pub snn_timesteps: u16,
    pub rope_theta_bits: u64,
    pub norm_eps_bits: u32,
    pub capabilities: ModelRoleCapabilities,
    pub arch_family: ModelArchFamily,
    pub default_weight_dtype: ScalarDType,
    pub default_compute_dtype: ScalarDType,
    pub tie_word_embeddings: bool,
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<ModelConfig>() == 64);
    assert!(core::mem::align_of::<ModelConfig>() == 8);
    assert!(core::mem::size_of::<NetRole>() == 2);
    assert!(core::mem::size_of::<Option<NetRole>>() == 2);
    assert!(core::mem::size_of::<ParamPathId>() == 4);
    assert!(core::mem::size_of::<Option<ParamPathId>>() == 4);
    assert!(core::mem::size_of::<AliasGroupId>() == 4);
    assert!(core::mem::size_of::<Option<AliasGroupId>>() == 4);
};

impl ModelConfig {
    pub const FLAG_MLA: u32 = 1 << 0;
    pub const FLAG_HYBRID_SSM: u32 = 1 << 1;
    pub const FLAG_DEFORM_PIN: u32 = 1 << 2;
    pub const FLAG_VISION: u32 = 1 << 3;
    pub const FLAG_AUDIO: u32 = 1 << 4;
    pub const FLAG_3D: u32 = 1 << 5;
    pub const FLAG_SPIKE: u32 = 1 << 6;

    pub fn simple_decoder(vocab: u32, hidden: u32, layers: u32, heads: u32) -> Self {
        Self {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: hidden * 4,
            num_hidden_layers: layers,
            num_attention_heads: heads,
            num_key_value_heads: heads,
            head_dim: if heads > 0 { hidden / heads } else { 0 },
            max_position_embeddings: 4096,
            num_experts: 0,
            num_experts_per_tok: 0,
            ssm_state_size: 0,
            snn_timesteps: 0,
            rope_theta_bits: 10_000.0_f64.to_bits(),
            norm_eps_bits: 1e-5_f32.to_bits(),
            capabilities: ModelRoleCapabilities::CAUSAL_LM.union(ModelRoleCapabilities::KV_CACHE),
            arch_family: ModelArchFamily::DecoderOnlyLlm,
            default_weight_dtype: ScalarDType::BF16,
            default_compute_dtype: ScalarDType::BF16,
            tie_word_embeddings: false,
            flags: 0,
        }
    }

    pub const fn rope_theta(&self) -> f64 {
        f64::from_bits(self.rope_theta_bits)
    }

    pub const fn norm_eps(&self) -> f32 {
        f32::from_bits(self.norm_eps_bits)
    }

    pub fn validate(&self) -> ModelResult<()> {
        if self.hidden_size == 0 {
            return Err(ModelError::InvalidArgument("ModelConfig::hidden_size must be > 0"));
        }
        if self.num_attention_heads > 0 && self.num_key_value_heads > self.num_attention_heads {
            return Err(ModelError::InvalidArgument(
                "ModelConfig::num_key_value_heads > num_attention_heads",
            ));
        }
        if self.num_experts_per_tok > self.num_experts {
            return Err(ModelError::InvalidArgument(
                "ModelConfig::num_experts_per_tok > num_experts",
            ));
        }
        if !self.norm_eps().is_finite() || self.norm_eps() <= 0.0 {
            return Err(ModelError::InvalidArgument("ModelConfig::norm_eps must be finite > 0"));
        }
        Ok(())
    }
}
