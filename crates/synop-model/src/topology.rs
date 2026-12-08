//! Class 155 — `crates/synop-model/src/topology.rs`:
//! Strict 3-Way Split Pillar #1 (Topology & Frozen Multi-Net DAG, 0B Weights/State/Training).
//!
//! Includes:
//! - [`NetRole`] (2B `NonZeroU16`), [`ModelArchFamily`] (1B), [`ModelRoleCapabilities`] (4B)
//! - [`ModelConfig`] (`#[repr(C)]`, **EXACT 64B**, `align(8)`, 0-pad)
//! - [`ParamPathId`] (4B), [`AliasGroupId`] (4B), [`PathGlobMatcher`] (0-regex), [`PathRegistry`]
//! - [`ModelGraphBuilder`] (Kahn DAG acyclicity proof) -> [`NetRegistry`] + [`ModelInstance`]
//! - Unified [`ModelError`] & [`ModelResult`]

use core::fmt;
use core::num::{NonZeroU16, NonZeroU32};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;
use synop_nn::{Module, ParamOverlay, PortModule, TensorPacket, UnaryModule, UnaryPortAdapter};

use crate::blake2b::Blake2b256;
use crate::weights::ParamOverlayResolver;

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
    pub const BACKBONE: Self = Self(NonZeroU16::new(1).unwrap());
    pub const VISION_ENCODER: Self = Self(NonZeroU16::new(2).unwrap());
    pub const AUDIO_ENCODER: Self = Self(NonZeroU16::new(3).unwrap());
    pub const POINT_CLOUD_ENCODER: Self = Self(NonZeroU16::new(4).unwrap());
    pub const MOLECULAR_ENCODER: Self = Self(NonZeroU16::new(5).unwrap());
    pub const SPIKE_ENCODER: Self = Self(NonZeroU16::new(6).unwrap());
    pub const PROJECTOR: Self = Self(NonZeroU16::new(7).unwrap());
    pub const LM_HEAD: Self = Self(NonZeroU16::new(8).unwrap());
    pub const DRAFT: Self = Self(NonZeroU16::new(9).unwrap());
    pub const POLICY: Self = Self(NonZeroU16::new(10).unwrap());
    pub const REF_POLICY: Self = Self(NonZeroU16::new(11).unwrap());
    pub const CRITIC: Self = Self(NonZeroU16::new(12).unwrap());
    pub const REWARD_HEAD: Self = Self(NonZeroU16::new(13).unwrap());
    pub const VAE_ENCODER: Self = Self(NonZeroU16::new(14).unwrap());
    pub const VAE_DECODER: Self = Self(NonZeroU16::new(15).unwrap());
    pub const DIFFUSION_UNET: Self = Self(NonZeroU16::new(16).unwrap());
    // Universal HF (Language / Multilingual / Enc-Dec / Diffusion-Flow / World / Physical AI) roles:
    pub const TEXT_ENCODER: Self = Self(NonZeroU16::new(17).unwrap());
    pub const CROSS_ATTN_DECODER: Self = Self(NonZeroU16::new(18).unwrap());
    pub const EMBEDDING: Self = Self(NonZeroU16::new(19).unwrap());
    pub const DYNAMICS_MODEL: Self = Self(NonZeroU16::new(20).unwrap());
    pub const WORLD_DECODER: Self = Self(NonZeroU16::new(21).unwrap());
    pub const NOISE_PREDICTOR: Self = Self(NonZeroU16::new(22).unwrap());
    pub const FLOW_VELOCITY_NET: Self = Self(NonZeroU16::new(23).unwrap());
    pub const PROPRIO_ENCODER: Self = Self(NonZeroU16::new(24).unwrap());
    pub const TACTILE_ENCODER: Self = Self(NonZeroU16::new(25).unwrap());
    pub const ACTION_EXPERT: Self = Self(NonZeroU16::new(26).unwrap());
    pub const ACTION_HEAD: Self = Self(NonZeroU16::new(27).unwrap());
    pub const PHYSICS_OPERATOR: Self = Self(NonZeroU16::new(28).unwrap());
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

// ============================================================================
// Deterministic Zero-Regex PathGlobMatcher & Frozen PathRegistry
// ============================================================================

/// Zero-regex deterministic glob matcher supporting `*` (single segment) and `**` (any segments),
/// plus exact prefix/suffix wildcard matching within a segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathGlobMatcher {
    pattern: Arc<str>,
    segments: Box<[String]>,
}

impl PathGlobMatcher {
    pub fn compile(pattern: &str) -> ModelResult<Self> {
        if pattern.is_empty() {
            return Err(ModelError::InvalidArgument("PathGlobMatcher pattern cannot be empty"));
        }
        let segments: Vec<String> = pattern.split('.').map(|s| s.to_string()).collect();
        Ok(Self {
            pattern: Arc::from(pattern),
            segments: segments.into_boxed_slice(),
        })
    }

    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Matches a path (either canonical `"role::a.b.c"` or local `"a.b.c"`).
    pub fn matches(&self, path: &str) -> bool {
        let local = path.split_once("::").map(|(_, r)| r).unwrap_or(path);
        let parts: Vec<&str> = local.split('.').collect();
        Self::match_segments(&self.segments, &parts)
    }

    fn match_segments(pat: &[String], parts: &[&str]) -> bool {
        match (pat.first(), parts.first()) {
            (None, None) => true,
            (Some(p), _) if p == "**" => {
                // `**` matches 0 or more segments
                Self::match_segments(&pat[1..], parts)
                    || (!parts.is_empty() && Self::match_segments(pat, &parts[1..]))
            }
            (Some(_), None) | (None, Some(_)) => false,
            (Some(p), Some(s)) => {
                Self::match_single_segment(p.as_bytes(), s.as_bytes())
                    && Self::match_segments(&pat[1..], &parts[1..])
            }
        }
    }

    fn match_single_segment(pat: &[u8], text: &[u8]) -> bool {
        let (mut pi, mut ti) = (0usize, 0usize);
        let (mut star_pi, mut star_ti) = (None, 0usize);
        while ti < text.len() {
            if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == text[ti]) {
                pi += 1;
                ti += 1;
            } else if pi < pat.len() && pat[pi] == b'*' {
                star_pi = Some(pi);
                star_ti = ti;
                pi += 1;
            } else if let Some(sp) = star_pi {
                pi = sp + 1;
                star_ti += 1;
                ti = star_ti;
            } else {
                return false;
            }
        }
        while pi < pat.len() && pat[pi] == b'*' {
            pi += 1;
        }
        pi == pat.len()
    }
}

/// Immutable descriptor for one registered parameter in [`PathRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDescriptor {
    pub id: ParamPathId,
    pub role: NetRole,
    pub canonical_path: Arc<str>,
    pub local_path: Arc<str>,
    pub shape: Box<[i64]>,
    pub storage_format: StorageFormat,
    pub numel: usize,
    pub alias_group: Option<AliasGroupId>,
    pub is_canonical_tie_owner: bool,
    pub requires_fp32_coord: bool,
}

/// Stage-2 frozen canonical parameter path & alias-group table (`"{net_role}::{param_path}"`).
#[derive(Debug, Clone)]
pub struct PathRegistry {
    params: Box<[ParamDescriptor]>,
    by_canonical: BTreeMap<Arc<str>, ParamPathId>,
    alias_members: BTreeMap<AliasGroupId, Box<[ParamPathId]>>,
}

impl PathRegistry {
    pub fn len(&self) -> usize {
        self.params.len()
    }

    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn params(&self) -> &[ParamDescriptor] {
        &self.params
    }

    pub fn get(&self, id: ParamPathId) -> Option<&ParamDescriptor> {
        self.params.get(id.dense_index())
    }

    pub fn require(&self, id: ParamPathId) -> ModelResult<&ParamDescriptor> {
        self.get(id).ok_or(ModelError::UnknownParamPathId(id))
    }

    pub fn id_of(&self, canonical_path: &str) -> Option<ParamPathId> {
        self.by_canonical.get(canonical_path).copied()
    }

    pub fn require_id(&self, canonical_path: &str) -> ModelResult<ParamPathId> {
        self.id_of(canonical_path)
            .ok_or_else(|| ModelError::UnknownParamPath(canonical_path.to_string()))
    }

    pub fn alias_groups(&self) -> &BTreeMap<AliasGroupId, Box<[ParamPathId]>> {
        &self.alias_members
    }

    pub fn group_members(&self, group: AliasGroupId) -> Option<&[ParamPathId]> {
        self.alias_members.get(&group).map(|b| b.as_ref())
    }

    pub fn total_parameter_count(&self) -> u64 {
        self.params.iter().map(|p| p.numel as u64).sum()
    }

    pub fn unique_tied_parameter_count(&self) -> u64 {
        self.params
            .iter()
            .filter(|p| p.alias_group.is_none() || p.is_canonical_tie_owner)
            .map(|p| p.numel as u64)
            .sum()
    }
}

// ============================================================================
// Topology Edge, ModelCard, SubnetDescriptor, NetRegistry, ModelGraphBuilder, ModelInstance
// ============================================================================

/// Directed edge between two subnets in the multi-net DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TopologyEdge {
    pub src: NetRole,
    pub dst: NetRole,
    pub flags: u32,
}

impl TopologyEdge {
    pub const EDGE_DATAFLOW: u32 = 1 << 0;
    pub const EDGE_RESIDUAL: u32 = 1 << 1;
    pub const EDGE_AUX_CONDITION: u32 = 1 << 2;

    pub const fn dataflow(src: NetRole, dst: NetRole) -> Self {
        Self {
            src,
            dst,
            flags: Self::EDGE_DATAFLOW,
        }
    }

    pub const fn is_dataflow(self) -> bool {
        (self.flags & Self::EDGE_DATAFLOW) != 0
    }
}

/// Immutable provenance metadata (`0B` weights / training state).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCard {
    pub model_id: Arc<str>,
    pub revision: Arc<str>,
    pub license: Arc<str>,
    pub arch_family: ModelArchFamily,
    pub capabilities: ModelRoleCapabilities,
    pub parameter_count_total: u64,
    pub parameter_count_tied_unique: u64,
    pub runtime_slot_count: u32,
    pub max_context_len: u32,
    pub vocab_size: u32,
    pub topology_fingerprint: u64,
    pub extra_tags: Box<[(Arc<str>, Arc<str>)]>,
}

impl ModelCard {
    pub fn new(
        model_id: impl Into<Arc<str>>,
        revision: impl Into<Arc<str>>,
        arch_family: ModelArchFamily,
        capabilities: ModelRoleCapabilities,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            revision: revision.into(),
            license: Arc::from("Apache-2.0"),
            arch_family,
            capabilities,
            parameter_count_total: 0,
            parameter_count_tied_unique: 0,
            runtime_slot_count: 0,
            max_context_len: 0,
            vocab_size: 0,
            topology_fingerprint: 0,
            extra_tags: Box::new([]),
        }
    }

    pub fn tag(&self, key: &str) -> Option<&str> {
        self.extra_tags
            .iter()
            .find(|(k, _)| k.as_ref() == key)
            .map(|(_, v)| v.as_ref())
    }

    pub fn with_counts(
        mut self,
        total_params: u64,
        tied_unique_params: u64,
        runtime_slots: u32,
        topology_fingerprint: u64,
    ) -> Self {
        self.parameter_count_total = total_params;
        self.parameter_count_tied_unique = tied_unique_params;
        self.runtime_slot_count = runtime_slots;
        self.topology_fingerprint = topology_fingerprint;
        self
    }
}

/// Named multi-port edge binding (`src_role.src_port -> dst_role.dst_port`) for multi-input/output DAGs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortEdgeBinding {
    pub src_role: NetRole,
    pub src_port: Arc<str>,
    pub dst_role: NetRole,
    pub dst_port: Arc<str>,
}

/// Frozen registered subnet descriptor inside [`NetRegistry`].
#[derive(Clone)]
pub struct SubnetDescriptor {
    pub role: NetRole,
    pub role_prefix: Arc<str>,
    pub module: Arc<dyn Module>,
    pub unary_entry: Option<Arc<dyn UnaryModule>>,
    pub port_entry: Option<Arc<dyn PortModule>>,
    pub param_range: core::ops::Range<usize>,
}

impl fmt::Debug for SubnetDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubnetDescriptor")
            .field("role", &self.role)
            .field("role_prefix", &self.role_prefix)
            .field("has_unary", &self.unary_entry.is_some())
            .field("has_port", &self.port_entry.is_some())
            .field("param_range", &self.param_range)
            .finish()
    }
}

/// Stage-2 frozen immutable multi-net DAG SSOT (0 locks, 0B weights/state).
#[derive(Debug)]
pub struct NetRegistry {
    subnets: Box<[SubnetDescriptor]>,
    edges: Box<[TopologyEdge]>,
    port_bindings: Box<[PortEdgeBinding]>,
    topo_order: Box<[NetRole]>,
    path_registry: Arc<PathRegistry>,
    param_to_role: Box<[NetRole]>,
    topology_fingerprint: u64,
}

impl NetRegistry {
    pub fn subnet(&self, role: NetRole) -> Option<&SubnetDescriptor> {
        self.subnets
            .binary_search_by_key(&role, |s| s.role)
            .ok()
            .map(|idx| &self.subnets[idx])
    }

    pub fn require_subnet(&self, role: NetRole) -> ModelResult<&SubnetDescriptor> {
        self.subnet(role).ok_or(ModelError::UnknownNetRole(role))
    }

    pub fn subnets(&self) -> &[SubnetDescriptor] {
        &self.subnets
    }

    pub fn edges(&self) -> &[TopologyEdge] {
        &self.edges
    }

    pub fn port_bindings(&self) -> &[PortEdgeBinding] {
        &self.port_bindings
    }

    pub fn outgoing_port_bindings(&self, role: NetRole) -> impl Iterator<Item = &PortEdgeBinding> {
        self.port_bindings.iter().filter(move |b| b.src_role == role)
    }

    pub fn topo_order(&self) -> &[NetRole] {
        &self.topo_order
    }

    pub fn outgoing_edges(&self, role: NetRole) -> impl Iterator<Item = &TopologyEdge> {
        self.edges.iter().filter(move |e| e.src == role)
    }

    pub fn has_directed_edge(&self, src: NetRole, dst: NetRole) -> bool {
        self.edges.iter().any(|e| e.src == src && e.dst == dst)
    }

    pub fn path_registry(&self) -> &Arc<PathRegistry> {
        &self.path_registry
    }

    pub fn role_of_param(&self, id: ParamPathId) -> Option<NetRole> {
        self.param_to_role.get(id.dense_index()).copied()
    }

    pub fn resolve_role_glob(&self, role: NetRole, matcher: &PathGlobMatcher) -> Vec<ParamPathId> {
        self.path_registry
            .params()
            .iter()
            .filter(|p| p.role == role && matcher.matches(&p.local_path))
            .map(|p| p.id)
            .collect()
    }

    pub const fn topology_fingerprint(&self) -> u64 {
        self.topology_fingerprint
    }
}

/// Stage-1 mutable multi-net DAG builder (`!Clone`), proving acyclicity via Kahn's algorithm on [`build`].
pub struct ModelGraphBuilder {
    config: ModelConfig,
    card_draft: Option<ModelCard>,
    device: DeviceHandle,
    subnets: BTreeMap<
        NetRole,
        (
            Arc<dyn Module>,
            Option<Arc<dyn UnaryModule>>,
            Option<Arc<dyn PortModule>>,
        ),
    >,
    edges: Vec<TopologyEdge>,
    port_bindings: Vec<PortEdgeBinding>,
    pending_ties: Vec<(String, String)>,
    fp32_coord_paths: BTreeSet<String>,
}

impl ModelGraphBuilder {
    pub fn new(config: ModelConfig, device: DeviceHandle) -> ModelResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            card_draft: None,
            device,
            subnets: BTreeMap::new(),
            edges: Vec::new(),
            port_bindings: Vec::new(),
            pending_ties: Vec::new(),
            fp32_coord_paths: BTreeSet::new(),
        })
    }

    pub fn with_card(mut self, card: ModelCard) -> Self {
        self.card_draft = Some(card);
        self
    }

    pub fn add_subnet(mut self, role: NetRole, module: Arc<dyn Module>) -> ModelResult<Self> {
        if self.subnets.contains_key(&role) {
            return Err(ModelError::DuplicateNetRole(role));
        }
        self.subnets.insert(role, (module, None, None));
        Ok(self)
    }

    pub fn add_unary_subnet(
        mut self,
        role: NetRole,
        module: Arc<dyn UnaryModule>,
    ) -> ModelResult<Self> {
        if self.subnets.contains_key(&role) {
            return Err(ModelError::DuplicateNetRole(role));
        }
        let as_mod: Arc<dyn Module> = module.clone();
        let as_port: Arc<dyn PortModule> = Arc::new(UnaryPortAdapter::new(Arc::clone(&module)));
        self.subnets.insert(role, (as_mod, Some(module), Some(as_port)));
        Ok(self)
    }

    /// Registers a multi-input / multi-output [`PortModule`] subnet (Enc-Dec cross-attention,
    /// DiT conditioning, World action-latent dynamics, VLA multi-sensor fusion, etc.).
    pub fn add_port_subnet(
        mut self,
        role: NetRole,
        module: Arc<dyn PortModule>,
    ) -> ModelResult<Self> {
        if self.subnets.contains_key(&role) {
            return Err(ModelError::DuplicateNetRole(role));
        }
        let as_mod: Arc<dyn Module> = module.clone();
        self.subnets.insert(role, (as_mod, None, Some(module)));
        Ok(self)
    }

    pub fn connect(mut self, edge: TopologyEdge) -> ModelResult<Self> {
        if edge.src == edge.dst {
            return Err(ModelError::TopologyCycle {
                remaining_roles: vec![edge.src],
            });
        }
        self.edges.push(edge);
        Ok(self)
    }

    /// Connects a named output port of `src_role` to a named input port of `dst_role`
    /// and registers the directed edge for Kahn DAG acyclicity verification.
    pub fn connect_ports(
        mut self,
        src_role: NetRole,
        src_port: impl Into<Arc<str>>,
        dst_role: NetRole,
        dst_port: impl Into<Arc<str>>,
    ) -> ModelResult<Self> {
        if src_role == dst_role {
            return Err(ModelError::TopologyCycle {
                remaining_roles: vec![src_role],
            });
        }
        if !self.edges.iter().any(|e| e.src == src_role && e.dst == dst_role) {
            self.edges.push(TopologyEdge::dataflow(src_role, dst_role));
        }
        self.port_bindings.push(PortEdgeBinding {
            src_role,
            src_port: src_port.into(),
            dst_role,
            dst_port: dst_port.into(),
        });
        Ok(self)
    }

    /// Requests an [`AliasGroupId`] tie between two canonical parameter paths (`"{role}::{local}"`).
    pub fn tie_param_paths(
        mut self,
        lhs_full_path: impl Into<String>,
        rhs_full_path: impl Into<String>,
    ) -> ModelResult<Self> {
        let lhs = lhs_full_path.into();
        let rhs = rhs_full_path.into();
        if lhs.is_empty() || rhs.is_empty() || lhs == rhs {
            return Err(ModelError::InvalidArgument("tie_param_paths requires two distinct non-empty paths"));
        }
        self.pending_ties.push((lhs, rhs));
        Ok(self)
    }

    /// Marks a canonical parameter path as `GATE-07` FP32 coordinate-pinned (`offset_proj`, `E(3)` coords).
    pub fn pin_fp32_coord_path(mut self, canonical_path: impl Into<String>) -> Self {
        self.fp32_coord_paths.insert(canonical_path.into());
        self
    }

    /// Proves DAG acyclicity via Kahn's algorithm, freezes [`PathRegistry`] & [`NetRegistry`],
    /// and returns an immutable [`ModelInstance`].
    pub fn build(self) -> ModelResult<ModelInstance> {
        if self.subnets.is_empty() {
            return Err(ModelError::InvalidArgument("ModelGraphBuilder requires >= 1 subnet"));
        }

        // 1. Validate edges & run Kahn topological sort.
        let mut indegree: BTreeMap<NetRole, usize> =
            self.subnets.keys().map(|&r| (r, 0usize)).collect();
        let mut adj: BTreeMap<NetRole, Vec<NetRole>> = BTreeMap::new();
        for e in &self.edges {
            if !self.subnets.contains_key(&e.src) {
                return Err(ModelError::UnknownNetRole(e.src));
            }
            if !self.subnets.contains_key(&e.dst) {
                return Err(ModelError::UnknownNetRole(e.dst));
            }
            adj.entry(e.src).or_default().push(e.dst);
            *indegree.get_mut(&e.dst).unwrap() += 1;
        }
        let mut queue: VecDeque<NetRole> = indegree
            .iter()
            .filter_map(|(&r, &d)| if d == 0 { Some(r) } else { None })
            .collect();
        let mut topo_order = Vec::with_capacity(self.subnets.len());
        while let Some(u) = queue.pop_front() {
            topo_order.push(u);
            if let Some(nexts) = adj.get(&u) {
                for &v in nexts {
                    let deg = indegree.get_mut(&v).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        queue.push_back(v);
                    }
                }
            }
        }
        if topo_order.len() != self.subnets.len() {
            let remaining_roles: Vec<NetRole> = indegree
                .into_iter()
                .filter_map(|(r, d)| if d > 0 { Some(r) } else { None })
                .collect();
            return Err(ModelError::TopologyCycle { remaining_roles });
        }

        // 2. Freeze canonical parameters & subnets (sorted ascending by NetRole).
        let mut params = Vec::new();
        let mut by_canonical: BTreeMap<Arc<str>, ParamPathId> = BTreeMap::new();
        let mut param_to_role = Vec::new();
        let mut subnet_descs = Vec::with_capacity(self.subnets.len());

        for (role, (module, unary_entry, port_entry)) in self.subnets {
            let prefix: Arc<str> = Arc::from(role.canonical_prefix());
            let start = params.len();
            for (local_name, tensor) in module.named_parameters("") {
                let canonical: Arc<str> = Arc::from(format!("{prefix}::{local_name}"));
                let id = ParamPathId::from_dense_index(params.len())
                    .ok_or(ModelError::InvalidArgument("ParamPathId overflow"))?;
                let auto_coord_pin = role == NetRole::POINT_CLOUD_ENCODER
                    || role == NetRole::MOLECULAR_ENCODER
                    || role == NetRole::PROPRIO_ENCODER
                    || role == NetRole::TACTILE_ENCODER
                    || role == NetRole::ACTION_HEAD
                    || local_name.contains("offset_proj")
                    || local_name.contains("coord")
                    || self.fp32_coord_paths.contains(canonical.as_ref());
                by_canonical.insert(Arc::clone(&canonical), id);
                param_to_role.push(role);
                params.push(ParamDescriptor {
                    id,
                    role,
                    canonical_path: canonical,
                    local_path: Arc::from(local_name),
                    shape: tensor_shape_i64(tensor).into_boxed_slice(),
                    storage_format: tensor.storage_format(),
                    numel: tensor.numel(),
                    alias_group: None,
                    is_canonical_tie_owner: false,
                    requires_fp32_coord: auto_coord_pin,
                });
            }
            let end = params.len();
            subnet_descs.push(SubnetDescriptor {
                role,
                role_prefix: prefix,
                module,
                unary_entry,
                port_entry,
                param_range: start..end,
            });
        }

        // 3. Build AliasGroupId equivalence classes (union-find over pending_ties).
        let n = params.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let mut tied_any = vec![false; n];
        for (lhs, rhs) in &self.pending_ties {
            let lid = *by_canonical
                .get(lhs.as_str())
                .ok_or_else(|| ModelError::UnknownParamPath(lhs.clone()))?;
            let rid = *by_canonical
                .get(rhs.as_str())
                .ok_or_else(|| ModelError::UnknownParamPath(rhs.clone()))?;
            let li = lid.dense_index();
            let ri = rid.dense_index();
            if params[li].shape != params[ri].shape
                || params[li].storage_format != params[ri].storage_format
            {
                return Err(ModelError::InvalidArgumentDetail(format!(
                    "cannot tie mismatched params {lhs} ({:?}, {:?}) and {rhs} ({:?}, {:?})",
                    params[li].shape,
                    params[li].storage_format,
                    params[ri].shape,
                    params[ri].storage_format
                )));
            }
            let rl = find(&mut parent, li);
            let rr = find(&mut parent, ri);
            if rl != rr {
                let root = rl.min(rr);
                let child = rl.max(rr);
                parent[child] = root;
            }
            tied_any[li] = true;
            tied_any[ri] = true;
        }
        let mut grouped: BTreeMap<usize, Vec<ParamPathId>> = BTreeMap::new();
        for i in 0..n {
            if tied_any[i] {
                let root = find(&mut parent, i);
                grouped.entry(root).or_default().push(params[i].id);
            }
        }
        let mut alias_members: BTreeMap<AliasGroupId, Box<[ParamPathId]>> = BTreeMap::new();
        for (gid_idx, (_, members)) in grouped.into_iter().enumerate() {
            let gid = AliasGroupId::new((gid_idx + 1) as u32).unwrap();
            for (pos, &pid) in members.iter().enumerate() {
                params[pid.dense_index()].alias_group = Some(gid);
                params[pid.dense_index()].is_canonical_tie_owner = pos == 0;
            }
            alias_members.insert(gid, members.into_boxed_slice());
        }

        // 4. Compute deterministic BLAKE2b-256 structural topology_fingerprint.
        let mut hasher = Blake2b256::with_personalization(Some(b"SynOP-Topo-v1.3\0"));
        hasher.update_u32(self.config.vocab_size);
        hasher.update_u32(self.config.hidden_size);
        hasher.update_u32(self.config.num_hidden_layers);
        for s in &subnet_descs {
            hasher.update_u32(s.role.raw() as u32);
        }
        for e in &self.edges {
            hasher.update_u32(e.src.raw() as u32);
            hasher.update_u32(e.dst.raw() as u32);
            hasher.update_u32(e.flags);
        }
        for p in &params {
            hasher.update(p.canonical_path.as_bytes());
            for &d in p.shape.iter() {
                hasher.update_u64(d as u64);
            }
            hasher.update_u32(p.alias_group.map(|g| g.raw()).unwrap_or(0));
        }
        let topology_fingerprint = hasher.finalize_u64();

        let path_registry = Arc::new(PathRegistry {
            params: params.into_boxed_slice(),
            by_canonical,
            alias_members,
        });

        let total_params = path_registry.total_parameter_count();
        let tied_unique = path_registry.unique_tied_parameter_count();
        let mut card = self.card_draft.unwrap_or_else(|| {
            ModelCard::new(
                "synop-model",
                "v1.3",
                self.config.arch_family,
                self.config.capabilities,
            )
        });
        card.max_context_len = self.config.max_position_embeddings;
        card.vocab_size = self.config.vocab_size;
        card = card.with_counts(
            total_params,
            tied_unique,
            subnet_descs.len() as u32,
            topology_fingerprint,
        );

        let registry = Arc::new(NetRegistry {
            subnets: subnet_descs.into_boxed_slice(),
            edges: self.edges.into_boxed_slice(),
            port_bindings: self.port_bindings.into_boxed_slice(),
            topo_order: topo_order.into_boxed_slice(),
            path_registry,
            param_to_role: param_to_role.into_boxed_slice(),
            topology_fingerprint,
        });

        Ok(ModelInstance {
            registry,
            card: Arc::new(card),
            config: self.config,
            device: self.device,
        })
    }
}

/// Immutable runtime model entity (`Clone`, `Send + Sync`, 0B training state).
/// Aliases: `ModelRuntime` / `IModelRuntime` (P9-R2).
#[derive(Clone, Debug)]
pub struct ModelInstance {
    registry: Arc<NetRegistry>,
    card: Arc<ModelCard>,
    config: ModelConfig,
    device: DeviceHandle,
}

pub type ModelRuntime = ModelInstance;

impl ModelInstance {
    pub fn registry(&self) -> &Arc<NetRegistry> {
        &self.registry
    }

    pub fn card(&self) -> &ModelCard {
        &self.card
    }

    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn capabilities(&self) -> ModelRoleCapabilities {
        self.config.capabilities
    }

    pub fn unified_paths(&self) -> &PathRegistry {
        self.registry.path_registry()
    }

    pub fn require_capabilities(&self, req: ModelRoleCapabilities) -> ModelResult<()> {
        if self.config.capabilities.contains(req) {
            Ok(())
        } else {
            Err(ModelError::MissingCapability {
                required: req,
                actual: self.config.capabilities,
            })
        }
    }

    /// Executes a single subnet's `UnaryModule::forward_infer` on `ctx` without parameter overlays.
    pub fn forward_role_unary(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.forward_role_unary_with_overlay(ctx, role, input, None)
    }

    /// Executes a single subnet with optional live [`ParamOverlayResolver`] (`WeightBank` or
    /// `AdapterBank`), resolving LoRA / DoRA / QLoRA / Steering / ParamTransform overlays onto
    /// ANY `UnaryModule` (including recursive `Sequential`/`ResidualBlock`, `Conv2d`, `LayerNorm`,
    /// quantized `Linear`, and custom user modules) via Layer 3's open `synop_nn::ParamOverlay` SPI
    /// with ZERO concrete downcasting and ZERO mutation of base weights (INV-5)!
    pub fn forward_role_unary_with_overlay(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<DenseTensor> {
        let desc = self.registry.require_subnet(role)?;
        let unary = desc.unary_entry.as_ref().ok_or(ModelError::InvalidArgument(
            "subnet does not implement UnaryModule",
        ))?;
        if let Some(resolver) = overlay {
            struct RoleParamOverlayAdapter<'a> {
                role_prefix: &'a str,
                paths: &'a PathRegistry,
                resolver: &'a dyn ParamOverlayResolver,
            }
            impl ParamOverlay for RoleParamOverlayAdapter<'_> {
                fn resolve(
                    &self,
                    ctx: &ComputeContext,
                    rel_path: &str,
                    base: &DenseTensor,
                ) -> ComputeResult<DenseTensor> {
                    let full = format!("{}::{rel_path}", self.role_prefix);
                    if let Some(pid) = self.paths.id_of(&full) {
                        self.resolver.resolve_param(ctx, pid, base).map_err(|_| {
                            ComputeError::InvalidArgument("Layer 4 ParamOverlayResolver failed")
                        })
                    } else {
                        Ok(base.clone())
                    }
                }
            }
            let adapter = RoleParamOverlayAdapter {
                role_prefix: desc.role_prefix.as_ref(),
                paths: self.unified_paths(),
                resolver,
            };
            return Ok(unary.forward_infer_with_overlay(ctx, input, "", &adapter)?);
        }
        Ok(unary.forward_infer(ctx, input)?)
    }

    /// Executes the directed `EDGE_DATAFLOW` chain starting at `entry_role` until a sink subnet.
    pub fn forward_dag_unary(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.forward_dag_unary_with_overlay(ctx, entry_role, input, None)
    }

    /// Executes the directed `EDGE_DATAFLOW` chain with live [`ParamOverlayResolver`] (`WeightBank` / `AdapterBank`)!
    pub fn forward_dag_unary_with_overlay(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<DenseTensor> {
        let mut cur_role = entry_role;
        let mut cur_tensor = self.forward_role_unary_with_overlay(ctx, cur_role, input, overlay)?;
        let max_hops = self.registry.subnets().len();
        for _ in 0..max_hops {
            let next_edge = self
                .registry
                .outgoing_edges(cur_role)
                .find(|e| e.is_dataflow());
            let Some(edge) = next_edge else {
                break;
            };
            cur_role = edge.dst;
            cur_tensor =
                self.forward_role_unary_with_overlay(ctx, cur_role, &cur_tensor, overlay)?;
        }
        Ok(cur_tensor)
    }

    /// Executes a single subnet through Layer 3's open [`PortModule`] SPI with optional live
    /// [`ParamOverlayResolver`] (zero concrete downcasting; works for ALL unary and multi-port modules!).
    pub fn forward_role_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        inputs: &TensorPacket,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<TensorPacket> {
        let desc = self.registry.require_subnet(role)?;
        let port_mod = desc.port_entry.as_ref().ok_or(ModelError::InvalidArgument(
            "subnet does not implement PortModule or UnaryModule",
        ))?;
        if let Some(resolver) = overlay {
            struct RolePortOverlayAdapter<'a> {
                role_prefix: &'a str,
                paths: &'a PathRegistry,
                resolver: &'a dyn ParamOverlayResolver,
            }
            impl ParamOverlay for RolePortOverlayAdapter<'_> {
                fn resolve(
                    &self,
                    ctx: &ComputeContext,
                    rel_path: &str,
                    base: &DenseTensor,
                ) -> ComputeResult<DenseTensor> {
                    let full = format!("{}::{rel_path}", self.role_prefix);
                    if let Some(pid) = self.paths.id_of(&full) {
                        self.resolver.resolve_param(ctx, pid, base).map_err(|_| {
                            ComputeError::InvalidArgument("Layer 4 ParamOverlayResolver failed")
                        })
                    } else {
                        Ok(base.clone())
                    }
                }
            }
            let adapter = RolePortOverlayAdapter {
                role_prefix: desc.role_prefix.as_ref(),
                paths: self.unified_paths(),
                resolver,
            };
            return Ok(port_mod.forward_ports_with_overlay(ctx, inputs, "", &adapter)?);
        }
        Ok(port_mod.forward_ports(ctx, inputs)?)
    }

    /// Executes the full multi-input / multi-output Kahn topological DAG across all reachable subnets
    /// (Language Enc-Dec cross-attention, Multimodal/Omni, Diffusion/Flow, World Models, Physical VLA)
    /// with live [`ParamOverlayResolver`]. Returns the output [`TensorPacket`] of every executed subnet.
    pub fn forward_dag_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        initial_inputs: &BTreeMap<NetRole, TensorPacket>,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<BTreeMap<NetRole, TensorPacket>> {
        let mut mailboxes: BTreeMap<NetRole, TensorPacket> = initial_inputs.clone();
        let mut outputs: BTreeMap<NetRole, TensorPacket> = BTreeMap::new();

        for &role in self.registry.topo_order() {
            let Some(pkt) = mailboxes.get(&role).cloned() else {
                continue; // Unreachable optional branch (e.g. inactive modality or draft subnet)
            };
            if pkt.is_empty() {
                continue;
            }
            let out_pkt = self.forward_role_ports_with_overlay(ctx, role, &pkt, overlay)?;
            // Route named PortEdgeBindings first (multi-input fan-in & multi-output fan-out).
            let mut routed_pairs: BTreeSet<(NetRole, NetRole)> = BTreeSet::new();
            for pb in self.registry.outgoing_port_bindings(role) {
                if let Some(t) = out_pkt.get(pb.src_port.as_ref()) {
                    mailboxes
                        .entry(pb.dst_role)
                        .or_default()
                        .insert(pb.dst_port.as_ref(), t.clone());
                    routed_pairs.insert((pb.src_role, pb.dst_role));
                }
            }
            // Also propagate default unary dataflow edges ("output" -> "input") if no explicit port binding.
            for e in self.registry.outgoing_edges(role) {
                if e.is_dataflow() && !routed_pairs.contains(&(e.src, e.dst)) {
                    if let Some(t) = out_pkt.get(TensorPacket::PORT_OUTPUT) {
                        mailboxes
                            .entry(e.dst)
                            .or_default()
                            .insert(TensorPacket::PORT_INPUT, t.clone());
                    }
                }
            }
            outputs.insert(role, out_pkt);
        }
        Ok(outputs)
    }
}
