//! Classes `134`, `136`, `140` — `PointsToAliasDb` (Memory Alias & WAW/WAR Hazard Verifier),
//! `GuardKey7Layer` & `SymbolicGuardCache` (7-Layer Compiled Graph Cache), and
//! `SynopModelContainer` (Zero-Pickle Standalone AOT Graph + Weight Binary Container).

mod aot_codec;
mod aot_container;

pub use aot_container::SynopModelContainer;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::ScalarDType;
use synop_hal::DeviceHandle;

use crate::executor::GraphExecutor;
use crate::ir::{IrGraph, ValueId};
use crate::passes::{MemoryPlan, StorageLoc};

// ============================================================================
// Class 134: Points-To Alias Database & WAW/WAR Memory Hazard Verifier
// ============================================================================

/// Live interval `[first_def, last_use]` for an SSA `ValueId` bound to a physical `StorageLoc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueLiveInterval {
    pub value: ValueId,
    pub loc: StorageLoc,
    pub def_node: usize,
    pub last_use_node: usize,
}

/// Class `134` `PointsToAliasDb`: maps every SSA value to its physical storage location,
/// computes live intervals, and statically proves ZERO WAW/WAR slot-overlap hazards!
#[derive(Debug, Clone)]
pub struct PointsToAliasDb {
    pub intervals: Vec<ValueLiveInterval>,
    pub slot_aliases: BTreeMap<usize, Vec<ValueId>>,
    pub hazard_count: usize,
}

impl PointsToAliasDb {
    pub fn analyze(graph: &IrGraph, plan: &MemoryPlan) -> ComputeResult<Self> {
        let n_vals = graph.values.len();
        let mut def_node = vec![0usize; n_vals];
        let mut last_use = vec![0usize; n_vals];

        for (step, node) in graph.nodes.iter().enumerate() {
            if !node.alive {
                continue;
            }
            for inp in node.op.inputs() {
                let idx = inp.0 as usize;
                last_use[idx] = last_use[idx].max(step);
            }
            for &out in &node.outputs {
                let idx = out.0 as usize;
                def_node[idx] = step;
                last_use[idx] = last_use[idx].max(step);
            }
        }
        // Graph outputs remain live through the final node!
        let end_step = graph.nodes.len();
        for &out in &graph.outputs {
            last_use[out.0 as usize] = end_step;
        }

        let mut intervals = Vec::new();
        let mut slot_aliases: BTreeMap<usize, Vec<ValueId>> = BTreeMap::new();
        for (i, &loc) in plan.locations.iter().enumerate() {
            if let StorageLoc::Slot(slot_idx) = loc {
                let iv = ValueLiveInterval {
                    value: ValueId(i as u32),
                    loc,
                    def_node: def_node[i],
                    last_use_node: last_use[i],
                };
                intervals.push(iv);
                slot_aliases.entry(slot_idx).or_default().push(ValueId(i as u32));
            }
        }

        // Verify zero live-interval overlap among values aliasing the same physical slot (WAW/WAR proof).
        let mut hazard_count = 0usize;
        for vals in slot_aliases.values() {
            for (a_i, a_val) in vals.iter().enumerate() {
                let va = a_val.0 as usize;
                for b_val in &vals[(a_i + 1)..] {
                    let vb = b_val.0 as usize;
                    // Strictly overlapping intervals `(def_a < last_b) && (def_b < last_a)` indicate a hazard!
                    if def_node[va] < last_use[vb] && def_node[vb] < last_use[va] {
                        hazard_count += 1;
                    }
                }
            }
        }

        Ok(Self {
            intervals,
            slot_aliases,
            hazard_count,
        })
    }

    pub fn verify_hazard_free(&self) -> ComputeResult<()> {
        if self.hazard_count > 0 {
            return Err(ComputeError::InvalidArgument(
                "PointsToAliasDb detected WAW/WAR slot overlap hazard",
            ));
        }
        Ok(())
    }

    pub fn may_alias(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        let loc_a = self.intervals.iter().find(|iv| iv.value == a).map(|iv| iv.loc);
        let loc_b = self.intervals.iter().find(|iv| iv.value == b).map(|iv| iv.loc);
        matches!((loc_a, loc_b), (Some(la), Some(lb)) if la == lb)
    }
}

// ============================================================================
// Class 136: 7-Layer GuardKey & Thread-Safe SymbolicGuardCache
// ============================================================================

/// Class `136` 7-Layer Guard Key protecting compiled graph / CUDA Graph reuse:
/// 1. `topology_fp` (graph structure digest)
/// 2. `input_shapes` (concrete runtime shapes)
/// 3. `input_dtypes` (concrete runtime ScalarDTypes)
/// 4. `device` (DeviceHandle)
/// 5. `precision_epoch` (L4 PrecisionMapManager guard epoch)
/// 6. `adapter_tag` (L4 AdapterBank active adapter tag; 0 = base)
/// 7. `sym_guard_digest` (SymEngine constraint signature)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GuardKey7Layer {
    pub topology_fp: u64,
    pub input_shapes: Vec<Vec<i64>>,
    pub input_dtypes: Vec<ScalarDType>,
    pub device: DeviceHandle,
    pub precision_epoch: u64,
    pub adapter_tag: u64,
    pub sym_guard_digest: u64,
}

/// Thread-safe compiled [`GraphExecutor`] cache keyed by [`GuardKey7Layer`] with hit/miss telemetry
/// and targeted epoch/adapter invalidation.
pub struct SymbolicGuardCache {
    entries: RwLock<HashMap<GuardKey7Layer, Arc<Mutex<GraphExecutor>>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for SymbolicGuardCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolicGuardCache {
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn get_or_compile<F>(
        &self,
        key: GuardKey7Layer,
        compile_fn: F,
    ) -> ComputeResult<Arc<Mutex<GraphExecutor>>>
    where
        F: FnOnce() -> ComputeResult<GraphExecutor>,
    {
        if let Some(hit) = self
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let exec = Arc::new(Mutex::new(compile_fn()?));
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, Arc::clone(&exec));
        Ok(exec)
    }

    pub fn invalidate_precision_epoch(&self, old_epoch: u64) -> usize {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|k, _| k.precision_epoch != old_epoch);
        before - map.len()
    }

    pub fn invalidate_adapter(&self, adapter_tag: u64) -> usize {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|k, _| k.adapter_tag != adapter_tag);
        before - map.len()
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    pub fn len(&self) -> usize {
        self.entries.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
