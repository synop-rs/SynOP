//! Class 160 — `crates/synop-model/src/modality.rs`:
//! 6-Family Multimodal Router, HERO 32B BLAKE2b-256 `ModalityHash` (P9-R4),
//! 48B `ModalitySpanHeader`, Pluggable `0-E0191` Input/Output Codecs & `GATE-07` FP32 Guard.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use synop_compute::{cat_dim, ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};

use crate::blake2b::Blake2b256;
use crate::state::{ModelStateContainer, StateSlotKey};
use crate::topology::{
    tensor_shape_i64, ModelError, ModelInstance, ModelResult, NetRegistry, NetRole,
};
use crate::weights::ParamOverlayResolver;

// ============================================================================
// 1B ModalityKind, HERO 32B BLAKE2b ModalityHash, 48B ModalitySpanHeader
// ============================================================================

/// Universal modality families covering Language/Multilingual, Multimodal/Omni,
/// World Models, Physical AI / Robotics, and open user-defined `Custom` sensors (1B Pure C99 POD).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModalityKind {
    TextToken = 0,
    VisionPatchVideo = 1,
    AudioSpectral = 2,
    PointCloudVoxel3d = 3,
    MolecularGraphE3 = 4,
    SpikeAerStream = 5,
    // Physical AI & World Model first-class modalities:
    Proprioception = 6,
    ActionChunk = 7,
    TactileForce = 8,
    DepthRgbd = 9,
    CameraPoseSe3 = 10,
    GaussianSplat3d = 11,
    SpatialFieldPde = 12,
    /// Open extension sentinel paired with `custom_modality_id: u16` in `ModalityId` / `ModalitySpanHeader`.
    Custom = 255,
}

impl ModalityKind {
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::TextToken => "text_token",
            Self::VisionPatchVideo => "vision_patch_video",
            Self::AudioSpectral => "audio_spectral",
            Self::PointCloudVoxel3d => "point_cloud_voxel_3d",
            Self::MolecularGraphE3 => "molecular_graph_e3",
            Self::SpikeAerStream => "spike_aer_stream",
            Self::Proprioception => "proprioception",
            Self::ActionChunk => "action_chunk",
            Self::TactileForce => "tactile_force",
            Self::DepthRgbd => "depth_rgbd",
            Self::CameraPoseSe3 => "camera_pose_se3",
            Self::GaussianSplat3d => "gaussian_splat_3d",
            Self::SpatialFieldPde => "spatial_field_pde",
            Self::Custom => "custom_modality",
        }
    }

    /// GATE-07: 3D geometric, E(3) molecular, robot kinematics (`Proprioception`, `ActionChunk`),
    /// `SE(3)` camera poses, tactile force/torque, and 3D Gaussian coordinates MUST stay FP32/FP64.
    pub const fn requires_fp32_coords(self) -> bool {
        matches!(
            self,
            Self::PointCloudVoxel3d
                | Self::MolecularGraphE3
                | Self::Proprioception
                | Self::ActionChunk
                | Self::TactileForce
                | Self::CameraPoseSe3
                | Self::GaussianSplat3d
        )
    }

    pub const fn default_encoder_role(self) -> NetRole {
        match self {
            Self::TextToken => NetRole::TEXT_ENCODER,
            Self::VisionPatchVideo | Self::DepthRgbd => NetRole::VISION_ENCODER,
            Self::AudioSpectral => NetRole::AUDIO_ENCODER,
            Self::PointCloudVoxel3d | Self::GaussianSplat3d => NetRole::POINT_CLOUD_ENCODER,
            Self::MolecularGraphE3 => NetRole::MOLECULAR_ENCODER,
            Self::SpikeAerStream => NetRole::SPIKE_ENCODER,
            Self::Proprioception | Self::CameraPoseSe3 => NetRole::PROPRIO_ENCODER,
            Self::ActionChunk => NetRole::ACTION_EXPERT,
            Self::TactileForce => NetRole::TACTILE_ENCODER,
            Self::SpatialFieldPde => NetRole::PHYSICS_OPERATOR,
            Self::Custom => NetRole::BACKBONE,
        }
    }
}

/// Open modality identifier pairing built-in [`ModalityKind`] with an optional `u16` custom sensor ID.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModalityId {
    pub kind: ModalityKind,
    pub _pad: u8,
    pub custom_id: u16,
}

impl ModalityId {
    pub const fn builtin(kind: ModalityKind) -> Self {
        Self {
            kind,
            _pad: 0,
            custom_id: 0,
        }
    }

    pub const fn custom(custom_id: u16) -> Self {
        Self {
            kind: ModalityKind::Custom,
            _pad: 0,
            custom_id,
        }
    }
}

/// Physical AI / Robotics continuous action safety bounds (joint limits & max step delta clamp).
#[derive(Debug, Clone)]
pub struct ActionSafetyBounds {
    pub lower: Vec<f32>,
    pub upper: Vec<f32>,
    pub max_abs_delta: Option<f32>,
}

impl ActionSafetyBounds {
    pub fn new(lower: Vec<f32>, upper: Vec<f32>, max_abs_delta: Option<f32>) -> ModelResult<Self> {
        if lower.is_empty() || lower.len() != upper.len() {
            return Err(ModelError::InvalidArgument(
                "ActionSafetyBounds lower/upper must be non-empty and equal length",
            ));
        }
        for (&lo, &hi) in lower.iter().zip(upper.iter()) {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(ModelError::InvalidArgument(
                    "ActionSafetyBounds requires finite lower <= upper",
                ));
            }
        }
        Ok(Self {
            lower,
            upper,
            max_abs_delta,
        })
    }

    /// Clamps a `[horizon, action_dim]` FP32 action chunk tensor safely on CPU/GPU,
    /// rejecting any NaN/Inf values before reaching robot actuators.
    pub fn clamp_action_chunk(
        &self,
        ctx: &ComputeContext,
        chunk: &DenseTensor,
        prev_action: Option<&[f32]>,
    ) -> ModelResult<DenseTensor> {
        if chunk.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
            return Err(ModelError::Fp32CoordPinViolation {
                path: "action_chunk::safety_clamp".to_owned(),
                format: chunk.storage_format(),
            });
        }
        let shape = tensor_shape_i64(chunk);
        let act_dim = self.lower.len();
        if shape.last().map_or(true, |&d| (d as usize) != act_dim) {
            return Err(ModelError::InvalidArgument(
                "action_chunk trailing dim != ActionSafetyBounds dim",
            ));
        }
        let mut vals = chunk.to_f32_vec(ctx)?;
        for &v in &vals {
            if !v.is_finite() {
                return Err(ModelError::InvalidArgument(
                    "non-finite value detected in physical action chunk",
                ));
            }
        }
        let horizon = vals.len() / act_dim;
        for h in 0..horizon {
            for d in 0..act_dim {
                let idx = h * act_dim + d;
                let mut v = vals[idx];
                if let Some(max_d) = self.max_abs_delta {
                    let prev_v = if h > 0 {
                        vals[(h - 1) * act_dim + d]
                    } else if let Some(pa) = prev_action {
                        pa.get(d).copied().unwrap_or(v)
                    } else {
                        v
                    };
                    v = v.clamp(prev_v - max_d, prev_v + max_d);
                }
                vals[idx] = v.clamp(self.lower[d], self.upper[d]);
            }
        }
        Ok(DenseTensor::from_f32_slice(ctx, &shape, &vals)?)
    }
}

/// Class 160 HERO Pure C99 POD: `#[repr(C, align(8))]`, **EXACT 32B** BLAKE2b-256 content digest.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModalityHash {
    pub digest: [u8; 32],
}

impl ModalityHash {
    pub const DOMAIN_PERSONAL: [u8; 16] = *b"SynOP-MM-v1.3\0\0\0";
    pub const NONE: Self = Self { digest: [0u8; 32] };

    pub fn from_payload_bytes(
        kind: ModalityKind,
        codec_id: u32,
        shape: &[i64],
        format: StorageFormat,
        raw_bytes: &[u8],
    ) -> Self {
        let mut h = Blake2b256::with_personalization(Some(&Self::DOMAIN_PERSONAL));
        h.update(&[kind as u8]);
        h.update_u32(codec_id);
        h.update_u32(shape.len() as u32);
        for &d in shape {
            h.update_u64(d as u64);
        }
        match format {
            StorageFormat::Dense(dt) => {
                h.update_u32(1);
                h.update_u32(dt as u32);
            }
            StorageFormat::BlockQuantized(qs) => {
                h.update_u32(2);
                h.update_u32(qs as u32);
            }
            StorageFormat::PackedSubByte(cf) => {
                h.update_u32(3);
                h.update_u32(cf.total_bits() as u32);
            }
            StorageFormat::BitPacked1 => {
                h.update_u32(4);
                h.update_u32(1);
            }
            StorageFormat::CustomFloat(cf) => {
                h.update_u32(5);
                h.update_u32(cf.total_bits() as u32);
            }
            StorageFormat::CustomQuant(cq) => {
                h.update_u32(6);
                h.update_u32(cq.raw() as u32);
            }
        }
        h.update(raw_bytes);
        Self {
            digest: h.finalize(),
        }
    }

    /// Folds multiple span hashes into a single 32B combined hash for L5 Prefix Radix Tree keys.
    pub fn fold_many(hashes: &[ModalityHash]) -> Self {
        if hashes.is_empty() {
            return Self::NONE;
        }
        let mut h = Blake2b256::with_personalization(Some(&Self::DOMAIN_PERSONAL));
        h.update(b"FOLD");
        h.update_u32(hashes.len() as u32);
        for mh in hashes {
            h.update(&mh.digest);
        }
        Self {
            digest: h.finalize(),
        }
    }
}

/// Class 160 `ModalitySpanHeader`: `#[repr(C)]`, **EXACT 48B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModalitySpanHeader {
    pub mm_hash: ModalityHash,
    pub token_offset: u32,
    pub token_len: u32,
    pub encoder_role: NetRole,
    pub kind: ModalityKind,
    pub flags: u8,
    pub custom_modality_id: u16,
    pub _pad: [u8; 2],
}

const _: () = {
    assert!(core::mem::size_of::<ModalityKind>() == 1);
    assert!(core::mem::size_of::<ModalityId>() == 4);
    assert!(core::mem::size_of::<ModalityHash>() == 32);
    assert!(core::mem::align_of::<ModalityHash>() == 8);
    assert!(core::mem::size_of::<ModalitySpanHeader>() == 48);
    assert!(core::mem::align_of::<ModalitySpanHeader>() == 8);
};

// ============================================================================
// Universal ModalityPayload (Built-In 13 Families + Custom(u16)) & GATE-07 Guard
// ============================================================================

/// Structured multimodal/physical/world payload carrying primary tensor + optional FP32/FP64 coordinates.
#[derive(Clone)]
pub struct ModalityPayload {
    pub kind: ModalityKind,
    pub custom_modality_id: u16,
    pub primary: DenseTensor,
    pub coords_fp32: Option<DenseTensor>,
}

impl ModalityPayload {
    pub fn new(kind: ModalityKind, primary: DenseTensor) -> ModelResult<Self> {
        let p = Self {
            kind,
            custom_modality_id: 0,
            primary,
            coords_fp32: None,
        };
        p.validate()?;
        Ok(p)
    }

    pub fn new_custom(custom_modality_id: u16, primary: DenseTensor) -> ModelResult<Self> {
        let p = Self {
            kind: ModalityKind::Custom,
            custom_modality_id,
            primary,
            coords_fp32: None,
        };
        p.validate()?;
        Ok(p)
    }

    pub fn with_coords_fp32(
        kind: ModalityKind,
        primary: DenseTensor,
        coords: DenseTensor,
    ) -> ModelResult<Self> {
        let p = Self {
            kind,
            custom_modality_id: 0,
            primary,
            coords_fp32: Some(coords),
        };
        p.validate()?;
        Ok(p)
    }

    pub const fn modality_id(&self) -> ModalityId {
        ModalityId {
            kind: self.kind,
            _pad: 0,
            custom_id: self.custom_modality_id,
        }
    }

    /// Enforces `GATE-07`: 3D PointCloud, E(3) Molecular, Proprioception, ActionChunk, TactileForce,
    /// CameraPoseSe3, and GaussianSplat3d tensors MUST be `Dense(F32)` or `Dense(F64)`.
    pub fn validate(&self) -> ModelResult<()> {
        if self.kind.requires_fp32_coords() {
            let is_high_prec = |fmt: StorageFormat| {
                matches!(
                    fmt,
                    StorageFormat::Dense(ScalarDType::F32) | StorageFormat::Dense(ScalarDType::F64)
                )
            };
            if let Some(c) = &self.coords_fp32 {
                if !is_high_prec(c.storage_format()) {
                    return Err(ModelError::Fp32CoordPinViolation {
                        path: format!("{}::coords", self.kind.canonical_name()),
                        format: c.storage_format(),
                    });
                }
            } else if !is_high_prec(self.primary.storage_format()) {
                return Err(ModelError::Fp32CoordPinViolation {
                    path: format!("{}::primary_coords", self.kind.canonical_name()),
                    format: self.primary.storage_format(),
                });
            }
        }
        Ok(())
    }
}

// ============================================================================
// Pluggable 0-E0191 Input/Output Codecs & Thread-Safe Registry
// ============================================================================

pub trait ModalityInputCodec: Send + Sync {
    fn codec_id(&self) -> u32;
    fn codec_name(&self) -> &'static str;
    fn modality_kind(&self) -> ModalityKind;
    fn encode_raw(
        &self,
        ctx: &ComputeContext,
        raw_bytes: &[u8],
    ) -> ModelResult<(ModalityPayload, ModalityHash)>;
    fn compute_content_hash(
        &self,
        ctx: &ComputeContext,
        payload: &ModalityPayload,
    ) -> ModelResult<ModalityHash>;
}

pub trait ModalityOutputCodec: Send + Sync {
    fn codec_id(&self) -> u32;
    fn codec_name(&self) -> &'static str;
    fn modality_kind(&self) -> ModalityKind;
    fn decode_tensor(
        &self,
        ctx: &ComputeContext,
        output: &DenseTensor,
        out_bytes: &mut Vec<u8>,
    ) -> ModelResult<()>;
}

const _: Option<&dyn ModalityInputCodec> = None;
const _: Option<&dyn ModalityOutputCodec> = None;

/// Built-in dense raw-f32 little-endian codec for any modality (`[tokens, feature_dim]`).
pub struct DenseF32ModalityCodec {
    id: u32,
    kind: ModalityKind,
    feature_dim: usize,
}

impl DenseF32ModalityCodec {
    pub const fn new(id: u32, kind: ModalityKind, feature_dim: usize) -> Self {
        Self {
            id,
            kind,
            feature_dim,
        }
    }
}

impl ModalityInputCodec for DenseF32ModalityCodec {
    fn codec_id(&self) -> u32 {
        self.id
    }

    fn codec_name(&self) -> &'static str {
        "dense_f32_le"
    }

    fn modality_kind(&self) -> ModalityKind {
        self.kind
    }

    fn encode_raw(
        &self,
        ctx: &ComputeContext,
        raw_bytes: &[u8],
    ) -> ModelResult<(ModalityPayload, ModalityHash)> {
        let row_bytes = self.feature_dim * 4;
        if row_bytes == 0 || raw_bytes.is_empty() || raw_bytes.len() % row_bytes != 0 {
            return Err(ModelError::InvalidArgument(
                "DenseF32ModalityCodec raw_bytes length not divisible by feature_dim * 4",
            ));
        }
        let tokens = raw_bytes.len() / row_bytes;
        let shape = [tokens as i64, self.feature_dim as i64];
        let tensor = DenseTensor::from_raw_bytes(
            ctx,
            &shape,
            StorageFormat::Dense(ScalarDType::F32),
            raw_bytes,
        )?;
        let payload = ModalityPayload::new(self.kind, tensor)?;
        let hash = ModalityHash::from_payload_bytes(
            self.kind,
            self.id,
            &shape,
            StorageFormat::Dense(ScalarDType::F32),
            raw_bytes,
        );
        Ok((payload, hash))
    }

    fn compute_content_hash(
        &self,
        ctx: &ComputeContext,
        payload: &ModalityPayload,
    ) -> ModelResult<ModalityHash> {
        let raw = payload.primary.to_raw_bytes(ctx)?;
        let shape = tensor_shape_i64(&payload.primary);
        Ok(ModalityHash::from_payload_bytes(
            payload.kind,
            self.id,
            &shape,
            payload.primary.storage_format(),
            &raw,
        ))
    }
}

impl ModalityOutputCodec for DenseF32ModalityCodec {
    fn codec_id(&self) -> u32 {
        self.id
    }

    fn codec_name(&self) -> &'static str {
        "dense_f32_le"
    }

    fn modality_kind(&self) -> ModalityKind {
        self.kind
    }

    fn decode_tensor(
        &self,
        ctx: &ComputeContext,
        output: &DenseTensor,
        out_bytes: &mut Vec<u8>,
    ) -> ModelResult<()> {
        let raw = output.to_raw_bytes(ctx)?;
        out_bytes.extend_from_slice(&raw);
        Ok(())
    }
}

/// Thread-safe pluggable multimodal codec registry (`0` monolithic decoders in L4).
#[derive(Default)]
pub struct ModalityCodecRegistry {
    input_codecs: RwLock<BTreeMap<ModalityKind, Arc<dyn ModalityInputCodec>>>,
    output_codecs: RwLock<BTreeMap<ModalityKind, Arc<dyn ModalityOutputCodec>>>,
}

impl ModalityCodecRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_input(&self, codec: Arc<dyn ModalityInputCodec>) -> ModelResult<()> {
        self.input_codecs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(codec.modality_kind(), codec);
        Ok(())
    }

    pub fn register_output(&self, codec: Arc<dyn ModalityOutputCodec>) -> ModelResult<()> {
        self.output_codecs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(codec.modality_kind(), codec);
        Ok(())
    }

    pub fn input_codec(&self, kind: ModalityKind) -> ModelResult<Arc<dyn ModalityInputCodec>> {
        self.input_codecs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&kind)
            .cloned()
            .ok_or(ModelError::MissingModalityCodec(kind as u8))
    }

    pub fn output_codec(&self, kind: ModalityKind) -> ModelResult<Arc<dyn ModalityOutputCodec>> {
        self.output_codecs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&kind)
            .cloned()
            .ok_or(ModelError::MissingModalityCodec(kind as u8))
    }
}

// ============================================================================
// EncoderProjectorBridge, EncodedModalityBatch & ModalityRouter
// ============================================================================

/// Declarative bridge from a modality encoder subnet (and optional projector) to the backbone.
#[derive(Debug, Clone)]
pub struct EncoderProjectorBridge {
    pub kind: ModalityKind,
    pub custom_modality_id: u16,
    pub encoder_role: NetRole,
    pub projector_role: Option<NetRole>,
    pub target_role: NetRole,
    pub output_dim: u32,
    pub requires_state_slot: Option<StateSlotKey>,
    pub requires_fp32_coords: bool,
}

impl EncoderProjectorBridge {
    pub fn new(
        kind: ModalityKind,
        encoder_role: NetRole,
        projector_role: Option<NetRole>,
        target_role: NetRole,
        output_dim: u32,
    ) -> ModelResult<Self> {
        if output_dim == 0 {
            return Err(ModelError::InvalidArgument("EncoderProjectorBridge output_dim must be > 0"));
        }
        Ok(Self {
            kind,
            custom_modality_id: 0,
            encoder_role,
            projector_role,
            target_role,
            output_dim,
            requires_state_slot: None,
            requires_fp32_coords: kind.requires_fp32_coords(),
        })
    }

    pub const fn with_custom_modality_id(mut self, custom_id: u16) -> Self {
        self.kind = ModalityKind::Custom;
        self.custom_modality_id = custom_id;
        self
    }

    pub const fn modality_id(&self) -> ModalityId {
        ModalityId {
            kind: self.kind,
            _pad: 0,
            custom_id: self.custom_modality_id,
        }
    }

    pub const fn with_state_slot(mut self, key: StateSlotKey) -> Self {
        self.requires_state_slot = Some(key);
        self
    }

    pub fn validate_against_registry(&self, registry: &NetRegistry) -> ModelResult<()> {
        registry.require_subnet(self.encoder_role)?;
        if let Some(pr) = self.projector_role {
            registry.require_subnet(pr)?;
        }
        registry.require_subnet(self.target_role)?;
        Ok(())
    }

    pub fn execute(
        &self,
        ctx: &ComputeContext,
        instance: &ModelInstance,
        payload: &ModalityPayload,
        mm_hash: ModalityHash,
        token_offset: u32,
        state: Option<&ModelStateContainer>,
    ) -> ModelResult<(DenseTensor, ModalitySpanHeader)> {
        self.execute_with_overlay(ctx, instance, payload, mm_hash, token_offset, state, None)
    }

    /// Executes encoder -> optional projector with live [`ParamOverlayResolver`] (`WeightBank` / `AdapterBank`),
    /// routing through Layer 3's open `synop_nn::ParamOverlay` SPI with zero base-weight mutation!
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_overlay(
        &self,
        ctx: &ComputeContext,
        instance: &ModelInstance,
        payload: &ModalityPayload,
        mm_hash: ModalityHash,
        token_offset: u32,
        state: Option<&ModelStateContainer>,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<(DenseTensor, ModalitySpanHeader)> {
        payload.validate()?;
        if let Some(req_slot) = self.requires_state_slot {
            let st = state.ok_or(ModelError::StateSlotMismatch(
                "EncoderProjectorBridge requires ModelStateContainer",
            ))?;
            let _ = st.require(req_slot)?;
        }
        let encoded = instance.forward_role_unary_with_overlay(
            ctx,
            self.encoder_role,
            &payload.primary,
            overlay,
        )?;
        let projected = if let Some(pr) = self.projector_role {
            instance.forward_role_unary_with_overlay(ctx, pr, &encoded, overlay)?
        } else {
            encoded
        };
        if projected.rank() != 2 || projected.dims()[1] != self.output_dim as usize {
            return Err(ModelError::InvalidArgumentDetail(format!(
                "projected modality {:?} shape {:?} != [tokens, {}]",
                self.kind,
                tensor_shape_i64(&projected),
                self.output_dim
            )));
        }
        let token_len = projected.dims()[0] as u32;
        let header = ModalitySpanHeader {
            mm_hash,
            token_offset,
            token_len,
            encoder_role: self.encoder_role,
            kind: self.kind,
            flags: if self.requires_fp32_coords { 1 } else { 0 },
            custom_modality_id: payload.custom_modality_id,
            _pad: [0u8; 2],
        };
        Ok((projected, header))
    }
}

/// Unified projected backbone sequence `[total_tokens, d_model]` + folded 32B `combined_mm_hash`.
#[derive(Clone)]
pub struct EncodedModalityBatch {
    pub embeddings: DenseTensor,
    pub spans: Box<[ModalitySpanHeader]>,
    pub combined_mm_hash: ModalityHash,
    pub total_tokens: u32,
}

impl EncodedModalityBatch {
    pub fn has_non_text_modality(&self) -> bool {
        self.spans.iter().any(|s| s.kind != ModalityKind::TextToken)
    }
}

/// Top-level 6-family multimodal orchestrator & backbone sequence splicer.
pub struct ModalityRouter {
    instance: Arc<ModelInstance>,
    codecs: Arc<ModalityCodecRegistry>,
    bridges: Box<[EncoderProjectorBridge]>,
    default_backbone_role: NetRole,
}

impl ModalityRouter {
    pub fn new(
        instance: Arc<ModelInstance>,
        codecs: Arc<ModalityCodecRegistry>,
        mut bridges: Vec<EncoderProjectorBridge>,
        default_backbone_role: NetRole,
    ) -> ModelResult<Self> {
        instance.registry().require_subnet(default_backbone_role)?;
        for b in &bridges {
            b.validate_against_registry(instance.registry())?;
        }
        bridges.sort_by_key(|b| b.modality_id());
        Ok(Self {
            instance,
            codecs,
            bridges: bridges.into_boxed_slice(),
            default_backbone_role,
        })
    }

    pub fn bridge_for(&self, kind: ModalityKind) -> Option<&EncoderProjectorBridge> {
        self.bridge_for_id(ModalityId::builtin(kind))
    }

    pub fn bridge_for_id(&self, id: ModalityId) -> Option<&EncoderProjectorBridge> {
        self.bridges
            .binary_search_by_key(&id, |b| b.modality_id())
            .ok()
            .map(|idx| &self.bridges[idx])
    }

    pub fn encode_and_project(
        &self,
        ctx: &ComputeContext,
        items: &[(ModalityPayload, ModalityHash)],
        state: Option<&ModelStateContainer>,
    ) -> ModelResult<EncodedModalityBatch> {
        self.encode_and_project_with_overlay(ctx, items, state, None)
    }

    /// Multimodal encode + project + splice with live [`ParamOverlayResolver`] (`WeightBank` / `AdapterBank` LoRA/QLoRA).
    pub fn encode_and_project_with_overlay(
        &self,
        ctx: &ComputeContext,
        items: &[(ModalityPayload, ModalityHash)],
        state: Option<&ModelStateContainer>,
        overlay: Option<&dyn ParamOverlayResolver>,
    ) -> ModelResult<EncodedModalityBatch> {
        if items.is_empty() {
            return Err(ModelError::InvalidArgument("encode_and_project requires >= 1 item"));
        }
        let mut projected_tensors = Vec::with_capacity(items.len());
        let mut spans = Vec::with_capacity(items.len());
        let mut hashes = Vec::with_capacity(items.len());
        let mut token_offset = 0u32;

        for (payload, mm_hash) in items {
            let bridge = self
                .bridge_for_id(payload.modality_id())
                .ok_or(ModelError::MissingModalityBridge(payload.kind as u8))?;
            let (proj, hdr) = bridge.execute_with_overlay(
                ctx,
                &self.instance,
                payload,
                *mm_hash,
                token_offset,
                state,
                overlay,
            )?;
            token_offset += hdr.token_len;
            hashes.push(hdr.mm_hash);
            spans.push(hdr);
            projected_tensors.push(proj);
        }

        let embeddings = if projected_tensors.len() == 1 {
            projected_tensors.pop().ok_or(ModelError::InvalidArgument(
                "projected_tensors unexpectedly empty",
            ))?
        } else {
            let refs: Vec<&DenseTensor> = projected_tensors.iter().collect();
            cat_dim(ctx, &refs, 0)?
        };
        let combined_mm_hash = ModalityHash::fold_many(&hashes);
        Ok(EncodedModalityBatch {
            embeddings,
            spans: spans.into_boxed_slice(),
            combined_mm_hash,
            total_tokens: token_offset,
        })
    }

    pub fn encode_raw_and_project(
        &self,
        ctx: &ComputeContext,
        raw_items: &[(ModalityKind, &[u8])],
        state: Option<&ModelStateContainer>,
    ) -> ModelResult<EncodedModalityBatch> {
        let mut decoded = Vec::with_capacity(raw_items.len());
        for &(kind, bytes) in raw_items {
            let codec = self.codecs.input_codec(kind)?;
            decoded.push(codec.encode_raw(ctx, bytes)?);
        }
        self.encode_and_project(ctx, &decoded, state)
    }

    pub fn decode_output(
        &self,
        ctx: &ComputeContext,
        kind: ModalityKind,
        output: &DenseTensor,
        out_bytes: &mut Vec<u8>,
    ) -> ModelResult<()> {
        let codec = self.codecs.output_codec(kind)?;
        codec.decode_tensor(ctx, output, out_bytes)
    }

    pub const fn default_backbone_role(&self) -> NetRole {
        self.default_backbone_role
    }
}
