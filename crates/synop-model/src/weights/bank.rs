use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_io::MmapFile;

use crate::topology::{
    tensor_shape_i64, AliasGroupId, ModelError, ModelResult, NetRegistry, NetRole, ParamPathId,
};

use super::manifest::{ParamOverlayResolver, WeightShardEntry};
use super::sources::WeightSource;

// ============================================================================
// 0B ZST AliasGroupVerifier, BoundWeightView, WeightBank, WeightBufferBinder
// ============================================================================

/// Stateless 0B Zero-Sized Type proving O(1) physical buffer identity (`raw_ptr + byte_offset`)
/// across all weight-tied parameter groups (turning silent tying cuts into immediate errors).
#[derive(Debug, Clone, Copy, Default)]
pub struct AliasGroupVerifier;

const _: () = {
    assert!(core::mem::size_of::<AliasGroupVerifier>() == 0);
};

impl AliasGroupVerifier {
    pub fn verify_all_groups(
        registry: &NetRegistry,
        slots: &[Option<DenseTensor>],
    ) -> ModelResult<()> {
        for &group in registry.path_registry().alias_groups().keys() {
            Self::verify_single_group(registry, group, slots)?;
        }
        Ok(())
    }

    pub fn verify_single_group(
        registry: &NetRegistry,
        group: AliasGroupId,
        slots: &[Option<DenseTensor>],
    ) -> ModelResult<()> {
        let Some(members) = registry.path_registry().group_members(group) else {
            return Ok(());
        };
        if members.len() < 2 {
            return Ok(());
        }
        let first = slots[members[0].dense_index()].as_ref().ok_or_else(|| {
            ModelError::AliasGroupMismatch {
                group,
                detail: format!("canonical member {:?} unbound", members[0]),
            }
        })?;
        let base_ptr = first.buffer().raw_ptr();
        let base_dev = first.device();
        let base_len = first.byte_len();
        for &m in &members[1..] {
            let t = slots[m.dense_index()].as_ref().ok_or_else(|| {
                ModelError::AliasGroupMismatch {
                    group,
                    detail: format!("tied member {m:?} unbound"),
                }
            })?;
            if t.buffer().raw_ptr() != base_ptr
                || t.device() != base_dev
                || t.byte_len() != base_len
            {
                return Err(ModelError::AliasGroupMismatch {
                    group,
                    detail: format!(
                        "VA/device break: canonical=0x{base_ptr:x}@{base_dev:?}, member {m:?}=0x{:x}@{:?}",
                        t.buffer().raw_ptr(),
                        t.device()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Zero-copy `Arc` buffer clone propagating the canonical tied weight across all group members.
    pub fn propagate_canonical_tie(
        registry: &NetRegistry,
        group: AliasGroupId,
        canonical_tensor: &DenseTensor,
        slots: &mut [Option<DenseTensor>],
    ) -> ModelResult<()> {
        let Some(members) = registry.path_registry().group_members(group) else {
            return Ok(());
        };
        for &m in members {
            slots[m.dense_index()] = Some(canonical_tensor.clone());
        }
        Ok(())
    }
}

/// Read-only export view (`0 id() keys`, `0 Pickle`) for checkpointing & translators.
#[derive(Clone, Copy)]
pub struct BoundWeightView<'a> {
    pub canonical_path: &'a str,
    pub tensor: &'a DenseTensor,
    pub path_id: ParamPathId,
    pub alias_group: Option<AliasGroupId>,
    pub role: NetRole,
    pub is_canonical_tie_owner: bool,
    pub is_read_only: bool,
}

/// Immutable / CoW dense parameter bank (`O(1)` lookup by [`ParamPathId`]).
/// Aliases: `WeightBufferView` / `IWeightBufferView` (P9-R2).
#[derive(Clone)]
pub struct WeightBank {
    registry: Arc<NetRegistry>,
    slots: Arc<[Option<DenseTensor>]>,
    pinned_mmaps: Arc<[Arc<MmapFile>]>,
    epoch: u64,
    bound_count: usize,
    is_frozen_readonly: bool,
}

pub type WeightBufferView = WeightBank;

impl WeightBank {
    pub fn registry(&self) -> &Arc<NetRegistry> {
        &self.registry
    }

    pub fn get(&self, id: ParamPathId) -> Option<&DenseTensor> {
        self.slots.get(id.dense_index()).and_then(|o| o.as_ref())
    }

    pub fn require(&self, id: ParamPathId) -> ModelResult<&DenseTensor> {
        self.get(id).ok_or(ModelError::UnknownParamPathId(id))
    }

    pub fn cow_replace(&self, updates: &[(ParamPathId, DenseTensor)]) -> ModelResult<Self> {
        if self.is_frozen_readonly {
            return Err(ModelError::ReadOnlyWeightBank);
        }
        let mut next: Vec<Option<DenseTensor>> = self.slots.iter().cloned().collect();
        for (id, t) in updates {
            let desc = self.registry.path_registry().require(*id)?;
            let t_shape = tensor_shape_i64(t);
            if t_shape.as_slice() != desc.shape.as_ref() || t.storage_format() != desc.storage_format {
                return Err(ModelError::InvalidArgumentDetail(format!(
                    "cow_replace mismatch for {}: expected {:?}/{:?}, got {:?}/{:?}",
                    desc.canonical_path,
                    desc.shape,
                    desc.storage_format,
                    t_shape,
                    t.storage_format()
                )));
            }
            if let Some(group) = desc.alias_group {
                AliasGroupVerifier::propagate_canonical_tie(&self.registry, group, t, &mut next)?;
            } else {
                next[id.dense_index()] = Some(t.clone());
            }
        }
        AliasGroupVerifier::verify_all_groups(&self.registry, &next)?;
        let bound_count = next.iter().filter(|s| s.is_some()).count();
        Ok(Self {
            registry: Arc::clone(&self.registry),
            slots: Arc::from(next.into_boxed_slice()),
            pinned_mmaps: Arc::clone(&self.pinned_mmaps),
            epoch: self.epoch + 1,
            bound_count,
            is_frozen_readonly: false,
        })
    }

    pub fn expose_raw_views(&self) -> impl Iterator<Item = BoundWeightView<'_>> {
        self.registry
            .path_registry()
            .params()
            .iter()
            .filter_map(move |desc| {
                let tensor = self.slots[desc.id.dense_index()].as_ref()?;
                Some(BoundWeightView {
                    canonical_path: desc.canonical_path.as_ref(),
                    tensor,
                    path_id: desc.id,
                    alias_group: desc.alias_group,
                    role: desc.role,
                    is_canonical_tie_owner: desc.is_canonical_tie_owner,
                    is_read_only: self.is_frozen_readonly,
                })
            })
    }

    /// Exports only unique physical tensors (skipping non-owner tied aliases to avoid checkpoint bloat).
    pub fn expose_unique_canonical_views(&self) -> impl Iterator<Item = BoundWeightView<'_>> {
        self.expose_raw_views()
            .filter(|v| v.alias_group.is_none() || v.is_canonical_tie_owner)
    }

    pub fn verify_complete(&self) -> ModelResult<()> {
        let expected = self.registry.path_registry().len();
        if self.bound_count != expected {
            return Err(ModelError::IncompleteWeightBinding {
                expected,
                actual: self.bound_count,
            });
        }
        Ok(())
    }

    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    pub const fn bound_count(&self) -> usize {
        self.bound_count
    }

    pub const fn is_frozen_readonly(&self) -> bool {
        self.is_frozen_readonly
    }

    /// Total unique physical bytes (tied weights counted once!).
    pub fn total_physical_bytes(&self) -> u64 {
        self.expose_unique_canonical_views()
            .map(|v| v.tensor.byte_len() as u64)
            .sum()
    }
}

impl ParamOverlayResolver for WeightBank {
    fn resolve_param(
        &self,
        _ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        Ok(self.get(id).cloned().unwrap_or_else(|| base.clone()))
    }

    fn has_overlay(&self, id: ParamPathId) -> bool {
        self.get(id).is_some()
    }

    fn overlay_epoch(&self) -> u64 {
        self.epoch
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        None
    }
}

/// Atomic all-or-nothing O(K) zero-copy weight binder.
pub struct WeightBufferBinder {
    registry: Arc<NetRegistry>,
    require_full_coverage: bool,
    verify_alias_groups: bool,
    freeze_readonly: bool,
}

impl WeightBufferBinder {
    pub fn new(registry: Arc<NetRegistry>) -> Self {
        Self {
            registry,
            require_full_coverage: true,
            verify_alias_groups: true,
            freeze_readonly: true,
        }
    }

    pub const fn with_full_coverage(mut self, req: bool) -> Self {
        self.require_full_coverage = req;
        self
    }

    pub const fn with_alias_verification(mut self, on: bool) -> Self {
        self.verify_alias_groups = on;
        self
    }

    pub const fn with_freeze_readonly(mut self, ro: bool) -> Self {
        self.freeze_readonly = ro;
        self
    }

    pub fn bind_from_source(
        &self,
        ctx: &ComputeContext,
        source: &dyn WeightSource,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let manifest = source.manifest();
        manifest.validate_against_registry(&self.registry)?;
        let paths = self.registry.path_registry();
        let mut reqs: Vec<(&WeightShardEntry, &[i64])> =
            Vec::with_capacity(manifest.entries().len());
        for e in manifest.entries() {
            let desc = paths.require(e.path_id)?;
            reqs.push((e, desc.shape.as_ref()));
        }
        let mut hydrated = Vec::with_capacity(reqs.len());
        source.hydrate_batch(ctx, &reqs, &mut hydrated)?;
        self.bind_batch_tensors(&hydrated, Vec::new(), epoch)
    }

    pub fn bind_batch_tensors(
        &self,
        bindings: &[(ParamPathId, DenseTensor)],
        pinned_mmaps: Vec<Arc<MmapFile>>,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let paths = self.registry.path_registry();
        let mut slots: Vec<Option<DenseTensor>> = vec![None; paths.len()];
        for (id, t) in bindings {
            let desc = paths.require(*id)?;
            let t_shape = tensor_shape_i64(t);
            if t_shape.as_slice() != desc.shape.as_ref() || t.storage_format() != desc.storage_format {
                return Err(ModelError::InvalidArgumentDetail(format!(
                    "bind mismatch for {}: expected {:?}/{:?}, got {:?}/{:?}",
                    desc.canonical_path,
                    desc.shape,
                    desc.storage_format,
                    t_shape,
                    t.storage_format()
                )));
            }
            slots[id.dense_index()] = Some(t.clone());
        }

        // Propagate canonical tied tensors if only the canonical owner was supplied in the source.
        for (&gid, members) in paths.alias_groups() {
            if let Some(canon) = slots[members[0].dense_index()].clone() {
                let any_missing = members[1..].iter().any(|m| slots[m.dense_index()].is_none());
                if any_missing {
                    AliasGroupVerifier::propagate_canonical_tie(
                        &self.registry,
                        gid,
                        &canon,
                        &mut slots,
                    )?;
                }
            }
        }

        let bound_count = slots.iter().filter(|s| s.is_some()).count();
        if self.require_full_coverage && bound_count != paths.len() {
            return Err(ModelError::IncompleteWeightBinding {
                expected: paths.len(),
                actual: bound_count,
            });
        }
        if self.verify_alias_groups {
            AliasGroupVerifier::verify_all_groups(&self.registry, &slots)?;
        }
        Ok(WeightBank {
            registry: Arc::clone(&self.registry),
            slots: Arc::from(slots.into_boxed_slice()),
            pinned_mmaps: Arc::from(pinned_mmaps.into_boxed_slice()),
            epoch,
            bound_count,
            is_frozen_readonly: self.freeze_readonly,
        })
    }

    pub fn bind_batch_by_name(
        &self,
        named: &[(&str, DenseTensor)],
        pinned_mmaps: Vec<Arc<MmapFile>>,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let paths = self.registry.path_registry();
        let mut resolved = Vec::with_capacity(named.len());
        for (name, t) in named {
            let id = paths.require_id(name)?;
            resolved.push((id, t.clone()));
        }
        self.bind_batch_tensors(&resolved, pinned_mmaps, epoch)
    }
}
