//! Layer 4 Unified Runtime Facade & Open [`ModelExecutor`] SPI (`0 E0191`).
//!
//! Unifies the strict 3-way split (`ModelInstance` topology + `WeightBank`/`AdapterBank` weights
//! + optional `PrecisionMapManager`, `ModalityRouter`, and Layer 3b `ActiveSessionRegistry`)
//!   behind an open, zero-downcast execution interface consumed by Layer 5 (`synop-serve`) and
//!   Layer 6 (`synop-framework`) with zero upward dependencies.

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_inspect::{ActiveSessionRegistry, ProbeSession, ProbeWeavePlan};
use synop_nn::TensorPacket;

use crate::adapter::{AdapterBank, AdapterId};
use crate::modality::{EncodedModalityBatch, ModalityHash, ModalityPayload, ModalityRouter};
use crate::precision::PrecisionMapManager;
use crate::state::ModelStateContainer;
use crate::topology::{
    ModelConfig, ModelError, ModelInstance, ModelResult, ModelRoleCapabilities, NetRegistry,
    NetRole,
};
use crate::weights::{ParamOverlayResolver, WeightBank};

/// Open dyn-compatible (`0 E0191`) Layer 4 execution SPI consumed by Layer 5 (`synop-serve`)
/// and Layer 6 (`synop-framework`) without coupling to concrete weight/adapter/AOT layouts.
pub trait ModelExecutor: Send + Sync {
    fn registry(&self) -> &Arc<NetRegistry>;
    fn config(&self) -> &ModelConfig;
    fn capabilities(&self) -> ModelRoleCapabilities;
    fn active_weight_epoch(&self) -> u64;
    fn active_adapter_tag(&self) -> Option<u64>;

    fn forward_role(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor>;

    fn forward_dag(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor>;

    fn forward_role_for_adapter(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor>;

    fn forward_dag_for_adapter(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor>;

    fn forward_dag_ports_for_adapter(
        &self,
        ctx: &ComputeContext,
        initial_inputs: &BTreeMap<NetRole, TensorPacket>,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<BTreeMap<NetRole, TensorPacket>>;
}

const _: Option<&dyn ModelExecutor> = None;

impl ModelExecutor for ModelInstance {
    fn registry(&self) -> &Arc<NetRegistry> {
        self.registry()
    }

    fn config(&self) -> &ModelConfig {
        self.config()
    }

    fn capabilities(&self) -> ModelRoleCapabilities {
        self.capabilities()
    }

    fn active_weight_epoch(&self) -> u64 {
        0
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        None
    }

    fn forward_role(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.forward_role_unary(ctx, role, input)
    }

    fn forward_dag(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.forward_dag_unary(ctx, entry_role, input)
    }

    fn forward_role_for_adapter(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor> {
        if adapter_override.is_some() {
            return Err(ModelError::InvalidArgument(
                "bare ModelInstance has no AdapterBank; use BoundModelRuntime for adapter overrides",
            ));
        }
        self.forward_role_unary(ctx, role, input)
    }

    fn forward_dag_for_adapter(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor> {
        if adapter_override.is_some() {
            return Err(ModelError::InvalidArgument(
                "bare ModelInstance has no AdapterBank; use BoundModelRuntime for adapter overrides",
            ));
        }
        self.forward_dag_unary(ctx, entry_role, input)
    }

    fn forward_dag_ports_for_adapter(
        &self,
        ctx: &ComputeContext,
        initial_inputs: &BTreeMap<NetRole, TensorPacket>,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<BTreeMap<NetRole, TensorPacket>> {
        if adapter_override.is_some() {
            return Err(ModelError::InvalidArgument(
                "bare ModelInstance has no AdapterBank; use BoundModelRuntime for adapter overrides",
            ));
        }
        self.forward_dag_ports_with_overlay(ctx, initial_inputs, None)
    }
}

/// Cohesive Layer 4 runtime assembly uniting immutable topology (`ModelInstance`),
/// swappable weights & multi-tenant overlays (`AdapterBank`), 4-domain `PrecisionMapManager`,
/// optional `ModalityRouter`, and optional Layer 3b `ActiveSessionRegistry` (`IInspectableModel`).
#[derive(Clone)]
pub struct BoundModelRuntime {
    instance: Arc<ModelInstance>,
    adapter_bank: Arc<AdapterBank>,
    precision: Option<Arc<PrecisionMapManager>>,
    modality_router: Option<Arc<ModalityRouter>>,
    inspect_registry: Option<Arc<ActiveSessionRegistry>>,
}

impl BoundModelRuntime {
    pub fn new(
        instance: Arc<ModelInstance>,
        adapter_bank: Arc<AdapterBank>,
    ) -> ModelResult<Self> {
        if instance.registry().topology_fingerprint()
            != adapter_bank.base_weights().registry().topology_fingerprint()
        {
            return Err(ModelError::InvalidArgument(
                "BoundModelRuntime topology mismatch between ModelInstance and AdapterBank",
            ));
        }
        Ok(Self {
            instance,
            adapter_bank,
            precision: None,
            modality_router: None,
            inspect_registry: None,
        })
    }

    pub fn with_precision(mut self, precision: Arc<PrecisionMapManager>) -> Self {
        self.precision = Some(precision);
        self
    }

    pub fn with_modality_router(mut self, router: Arc<ModalityRouter>) -> Self {
        self.modality_router = Some(router);
        self
    }

    pub fn with_inspect_registry(mut self, reg: Arc<ActiveSessionRegistry>) -> Self {
        self.inspect_registry = Some(reg);
        self
    }

    pub fn instance(&self) -> &Arc<ModelInstance> {
        &self.instance
    }

    pub fn adapter_bank(&self) -> &Arc<AdapterBank> {
        &self.adapter_bank
    }

    pub fn precision(&self) -> Option<&Arc<PrecisionMapManager>> {
        self.precision.as_ref()
    }

    pub fn modality_router(&self) -> Option<&Arc<ModalityRouter>> {
        self.modality_router.as_ref()
    }

    pub fn inspect_registry(&self) -> Option<&Arc<ActiveSessionRegistry>> {
        self.inspect_registry.as_ref()
    }

    /// Zero-downtime base weight hot-swap preserving all resident multi-tenant adapters.
    pub fn swap_base_weights(&self, new_bank: Arc<WeightBank>) -> ModelResult<u64> {
        self.adapter_bank.swap_base_weights(new_bank)
    }

    /// Encodes and projects multimodal inputs through the bound `ModalityRouter` + `AdapterBank` overlay.
    pub fn encode_modalities_for_adapter(
        &self,
        ctx: &ComputeContext,
        items: &[(ModalityPayload, ModalityHash)],
        state: Option<&ModelStateContainer>,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<EncodedModalityBatch> {
        let router = self
            .modality_router
            .as_ref()
            .ok_or(ModelError::InvalidArgument("no ModalityRouter attached to BoundModelRuntime"))?;
        let scoped = self.adapter_bank.scoped_overlay(adapter_override)?;
        router.encode_and_project_with_overlay(ctx, items, state, Some(&scoped))
    }

    /// `IInspectableModel` bridge: attaches a Layer 3b `synop-inspect` probe session with 0% overhead when unused.
    pub fn attach_probe_session(
        &self,
        plan: ProbeWeavePlan,
        max_records: usize,
        max_bytes: usize,
    ) -> ModelResult<ProbeSession> {
        let reg = self
            .inspect_registry
            .as_ref()
            .ok_or(ModelError::InvalidArgument("no ActiveSessionRegistry attached to BoundModelRuntime"))?;
        reg.attach_global(plan, max_records, max_bytes)
            .map_err(|e| ModelError::InvalidArgumentDetail(format!("inspect attach failed: {e}")))
    }
}

impl ModelExecutor for BoundModelRuntime {
    fn registry(&self) -> &Arc<NetRegistry> {
        self.instance.registry()
    }

    fn config(&self) -> &ModelConfig {
        self.instance.config()
    }

    fn capabilities(&self) -> ModelRoleCapabilities {
        self.instance.capabilities()
    }

    fn active_weight_epoch(&self) -> u64 {
        self.adapter_bank.overlay_epoch()
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        self.adapter_bank.active_adapter_tag()
    }

    fn forward_role(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.instance.forward_role_unary_with_overlay(
            ctx,
            role,
            input,
            Some(self.adapter_bank.as_ref()),
        )
    }

    fn forward_dag(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        self.instance.forward_dag_unary_with_overlay(
            ctx,
            entry_role,
            input,
            Some(self.adapter_bank.as_ref()),
        )
    }

    fn forward_role_for_adapter(
        &self,
        ctx: &ComputeContext,
        role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor> {
        let scoped = self.adapter_bank.scoped_overlay(adapter_override)?;
        self.instance
            .forward_role_unary_with_overlay(ctx, role, input, Some(&scoped))
    }

    fn forward_dag_for_adapter(
        &self,
        ctx: &ComputeContext,
        entry_role: NetRole,
        input: &DenseTensor,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<DenseTensor> {
        let scoped = self.adapter_bank.scoped_overlay(adapter_override)?;
        self.instance
            .forward_dag_unary_with_overlay(ctx, entry_role, input, Some(&scoped))
    }

    fn forward_dag_ports_for_adapter(
        &self,
        ctx: &ComputeContext,
        initial_inputs: &BTreeMap<NetRole, TensorPacket>,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<BTreeMap<NetRole, TensorPacket>> {
        let scoped = self.adapter_bank.scoped_overlay(adapter_override)?;
        self.instance
            .forward_dag_ports_with_overlay(ctx, initial_inputs, Some(&scoped))
    }
}
