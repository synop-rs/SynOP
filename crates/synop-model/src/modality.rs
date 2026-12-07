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

/// 6 modality families (1B Pure C99 POD).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModalityKind {
    TextToken = 0,
    VisionPatchVideo = 1,
    AudioSpectral = 2,
    PointCloudVoxel3d = 3,
    MolecularGraphE3 = 4,
    SpikeAerStream = 5,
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
        }
    }

    /// GATE-07: 3D geometric / E(3) molecular coordinates MUST remain Dense(F32).
    pub const fn requires_fp32_coords(self) -> bool {
        matches!(self, Self::PointCloudVoxel3d | Self::MolecularGraphE3)
    }

    pub const fn default_encoder_role(self) -> NetRole {
        match self {
            Self::TextToken => NetRole::BACKBONE,
            Self::VisionPatchVideo => NetRole::VISION_ENCODER,
            Self::AudioSpectral => NetRole::AUDIO_ENCODER,
            Self::PointCloudVoxel3d => NetRole::POINT_CLOUD_ENCODER,
            Self::MolecularGraphE3 => NetRole::MOLECULAR_ENCODER,
            Self::SpikeAerStream => NetRole::SPIKE_ENCODER,
        }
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
    pub _pad: [u8; 4],
}

const _: () = {
    assert!(core::mem::size_of::<ModalityKind>() == 1);
    assert!(core::mem::size_of::<ModalityHash>() == 32);
    assert!(core::mem::align_of::<ModalityHash>() == 8);
    assert!(core::mem::size_of::<ModalitySpanHeader>() == 48);
    assert!(core::mem::align_of::<ModalitySpanHeader>() == 8);
};

// ============================================================================
// 6-Family ModalityPayload & GATE-07 Coordinate Validation
// ============================================================================

/// Structured multimodal payload carrying primary tensor + optional 3D FP32 coordinates.
#[derive(Clone)]
pub struct ModalityPayload {
    pub kind: ModalityKind,
    pub primary: DenseTensor,
    pub coords_fp32: Option<DenseTensor>,
}

impl ModalityPayload {
    pub fn new(kind: ModalityKind, primary: DenseTensor) -> ModelResult<Self> {
        let p = Self {
            kind,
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
            primary,
            coords_fp32: Some(coords),
        };
        p.validate()?;
        Ok(p)
    }

    /// Enforces `GATE-07`: 3D PointCloud / E(3) Molecular coordinates MUST be `Dense(F32)`.
    pub fn validate(&self) -> ModelResult<()> {
        if self.kind.requires_fp32_coords() {
            if let Some(c) = &self.coords_fp32 {
                if c.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
                    return Err(ModelError::Fp32CoordPinViolation {
                        path: format!("{}::coords", self.kind.canonical_name()),
                        format: c.storage_format(),
                    });
                }
            } else if self.primary.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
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
            .unwrap()
            .insert(codec.modality_kind(), codec);
        Ok(())
    }

    pub fn register_output(&self, codec: Arc<dyn ModalityOutputCodec>) -> ModelResult<()> {
        self.output_codecs
            .write()
            .unwrap()
            .insert(codec.modality_kind(), codec);
        Ok(())
    }

    pub fn input_codec(&self, kind: ModalityKind) -> ModelResult<Arc<dyn ModalityInputCodec>> {
        self.input_codecs
            .read()
            .unwrap()
            .get(&kind)
            .cloned()
            .ok_or(ModelError::MissingModalityCodec(kind as u8))
    }

    pub fn output_codec(&self, kind: ModalityKind) -> ModelResult<Arc<dyn ModalityOutputCodec>> {
        self.output_codecs
            .read()
            .unwrap()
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
            encoder_role,
            projector_role,
            target_role,
            output_dim,
            requires_state_slot: None,
            requires_fp32_coords: kind.requires_fp32_coords(),
        })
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
            _pad: [0u8; 4],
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
        bridges.sort_by_key(|b| b.kind);
        Ok(Self {
            instance,
            codecs,
            bridges: bridges.into_boxed_slice(),
            default_backbone_role,
        })
    }

    pub fn bridge_for(&self, kind: ModalityKind) -> Option<&EncoderProjectorBridge> {
        self.bridges
            .binary_search_by_key(&kind, |b| b.kind)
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
                .bridge_for(payload.kind)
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
            projected_tensors.pop().unwrap()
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
