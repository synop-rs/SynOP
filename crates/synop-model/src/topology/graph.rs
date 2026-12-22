use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::DeviceHandle;
use synop_nn::{Module, ParamOverlay, PortModule, TensorPacket, UnaryModule, UnaryPortAdapter};

use crate::blake2b::Blake2b256;
use crate::weights::ParamOverlayResolver;

use super::registry::{
    ModelCard, NetRegistry, ParamDescriptor, PathRegistry, PortEdgeBinding, SubnetDescriptor,
    TopologyEdge,
};
use super::types::{
    tensor_shape_i64, AliasGroupId, ModelConfig, ModelError, ModelResult, ModelRoleCapabilities,
    NetRole, ParamPathId,
};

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
            if let Some(deg) = indegree.get_mut(&e.dst) {
                *deg += 1;
            }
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
                    if let Some(deg) = indegree.get_mut(&v) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(v);
                        }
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
            let gid = AliasGroupId::new((gid_idx + 1) as u32)
                .ok_or(ModelError::InvalidArgument("AliasGroupId overflow"))?;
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
