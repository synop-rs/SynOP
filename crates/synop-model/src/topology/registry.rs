use core::fmt;
use std::collections::BTreeMap;
use std::sync::Arc;

use synop_dtype::StorageFormat;
use synop_nn::{Module, PortModule, UnaryModule};

use super::types::{
    AliasGroupId, ModelArchFamily, ModelError, ModelResult, ModelRoleCapabilities, NetRole,
    ParamPathId,
};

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
    pub(super) params: Box<[ParamDescriptor]>,
    pub(super) by_canonical: BTreeMap<Arc<str>, ParamPathId>,
    pub(super) alias_members: BTreeMap<AliasGroupId, Box<[ParamPathId]>>,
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
    pub(super) subnets: Box<[SubnetDescriptor]>,
    pub(super) edges: Box<[TopologyEdge]>,
    pub(super) port_bindings: Box<[PortEdgeBinding]>,
    pub(super) topo_order: Box<[NetRole]>,
    pub(super) path_registry: Arc<PathRegistry>,
    pub(super) param_to_role: Box<[NetRole]>,
    pub(super) topology_fingerprint: u64,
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
