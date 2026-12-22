use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dist::{
    FragmentCausalBound, HierarchicalExchangeMode, HierarchicalExchangeStats,
    HierarchicalKvExchange, KvClipStats, MagiSparseBalancePolicy, MagiSparseCpEngine,
    MagiSparseDispatchPlan, MagiSparseDispatcher, MaskAwareKvClipper, PipelineAction,
    PipelineSchedule1F1B, SeqChunkSlice,
};

use super::mesh_dtensor::{NativeDeviceMesh, dist_err};

// ============================================================================
// 1F1B Pipeline Parallelism
// ============================================================================

#[napi(object)]
pub struct PipelineActionItem {
    pub kind: String,
    pub microbatch: u32,
}

#[napi(object)]
pub struct StageScheduleResult {
    pub actions: Vec<PipelineActionItem>,
    pub peak_in_flight: u32,
}

fn map_stage_schedule(acts: Vec<PipelineAction>, peak: usize) -> StageScheduleResult {
    let actions = acts
        .into_iter()
        .map(|a| match a {
            PipelineAction::Forward { microbatch } => PipelineActionItem {
                kind: "forward".to_string(),
                microbatch: microbatch as u32,
            },
            PipelineAction::Backward { microbatch } => PipelineActionItem {
                kind: "backward".to_string(),
                microbatch: microbatch as u32,
            },
        })
        .collect();
    StageScheduleResult {
        actions,
        peak_in_flight: peak as u32,
    }
}

/// 1F1B Pipeline Parallelism schedule generator (`synop_dist::PipelineSchedule1F1B`).
#[napi]
pub struct NativePipelineSchedule1F1B {
    inner: PipelineSchedule1F1B,
}

#[napi]
impl NativePipelineSchedule1F1B {
    #[napi(constructor)]
    pub fn new(num_stages: u32, num_microbatches: u32) -> Result<Self> {
        let inner = PipelineSchedule1F1B::new(num_stages as usize, num_microbatches as usize)
            .map_err(dist_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn stage_schedule(&self, stage_idx: u32) -> Result<StageScheduleResult> {
        let (acts, peak) = self
            .inner
            .stage_schedule(stage_idx as usize)
            .map_err(dist_err)?;
        Ok(map_stage_schedule(acts, peak))
    }
}

#[napi]
pub fn dist_pipeline_1f1b_schedule(
    num_stages: u32,
    num_microbatches: u32,
    stage_idx: u32,
) -> Result<StageScheduleResult> {
    let sched = PipelineSchedule1F1B::new(num_stages as usize, num_microbatches as usize)
        .map_err(dist_err)?;
    let (acts, peak) = sched.stage_schedule(stage_idx as usize).map_err(dist_err)?;
    Ok(map_stage_schedule(acts, peak))
}

// ============================================================================
// MagiSparse Context Parallelism, KV Clipping & Hierarchical KV Exchange
// ============================================================================

#[napi(object)]
pub struct KvClipStatsInfo {
    pub full_kv_tokens_pair_sum: u32,
    pub clipped_kv_tokens_pair_sum: u32,
    pub saved_ratio: f64,
}

#[napi(object)]
pub struct HierarchicalExchangeInfo {
    pub flat_inter_node_tokens: u32,
    pub actual_inter_node_tokens: u32,
    pub peak_nic_tokens: u32,
    pub inter_node_reduction_factor: f64,
}

#[napi(object)]
pub struct FragmentCausalBoundInfo {
    pub doc_id: u32,
    pub q_local_start: u32,
    pub q_len: u32,
    pub k_local_start: u32,
    pub k_len: u32,
    pub causal_offset: i64,
    pub max_needed_k_exclusive: u32,
}

#[napi(object)]
pub struct SeqChunkSliceInfo {
    pub doc_id: u32,
    pub doc_offset: u32,
    pub len: u32,
    pub global_start: u32,
    pub flop_weight: BigInt,
}

#[napi]
pub struct NativeMagiSparsePlan {
    inner: MagiSparseDispatchPlan,
}

#[napi]
impl NativeMagiSparsePlan {
    #[napi(factory)]
    pub fn plan(
        doc_lengths: Vec<u32>,
        chunk_size: u32,
        cp_size: u32,
        policy: Option<String>,
        ranks_per_node: Option<u32>,
    ) -> Result<Self> {
        let lens: Vec<usize> = doc_lengths.into_iter().map(|d| d as usize).collect();
        let pol = match policy
            .as_deref()
            .unwrap_or("min_heap")
            .to_ascii_lowercase()
            .as_str()
        {
            "min_heap" => MagiSparseBalancePolicy::MinHeap,
            "topology_aware" => MagiSparseBalancePolicy::TopologyAware {
                ranks_per_node: ranks_per_node.unwrap_or(1) as usize,
            },
            other => return Err(Error::from_reason(format!("unknown policy '{other}'"))),
        };
        let inner =
            MagiSparseDispatcher::plan(&lens, chunk_size as usize, cp_size as usize, pol)
                .map_err(dist_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn cp_size(&self) -> u32 {
        self.inner.cp_size as u32
    }

    #[napi(getter)]
    pub fn total_tokens(&self) -> u32 {
        self.inner.total_tokens as u32
    }

    #[napi(getter)]
    pub fn padding_tokens(&self) -> u32 {
        self.inner.padding_tokens as u32
    }

    #[napi(getter)]
    pub fn rank_tokens(&self) -> Vec<u32> {
        self.inner.rank_tokens.iter().map(|&t| t as u32).collect()
    }

    #[napi(getter)]
    pub fn rank_flops(&self) -> Vec<BigInt> {
        self.inner
            .rank_flops
            .iter()
            .copied()
            .map(BigInt::from)
            .collect()
    }

    #[napi]
    pub fn flop_imbalance_ratio(&self) -> f64 {
        self.inner.flop_imbalance_ratio()
    }

    #[napi]
    pub fn fragment_indices(&self, q_rank: u32, k_rank: u32) -> Vec<FragmentCausalBoundInfo> {
        self.inner
            .fragment_indices(q_rank as usize, k_rank as usize)
            .into_iter()
            .map(|f: FragmentCausalBound| FragmentCausalBoundInfo {
                doc_id: f.doc_id as u32,
                q_local_start: f.q_local_start as u32,
                q_len: f.q_len as u32,
                k_local_start: f.k_local_start as u32,
                k_len: f.k_len as u32,
                causal_offset: f.causal_offset as i64,
                max_needed_k_exclusive: f.max_needed_k_exclusive() as u32,
            })
            .collect()
    }

    #[napi]
    pub fn rank_slices(&self, rank: u32) -> Result<Vec<SeqChunkSliceInfo>> {
        let slices: &[SeqChunkSlice] = self
            .inner
            .rank_chunks
            .get(rank as usize)
            .ok_or_else(|| Error::from_reason(format!("rank {rank} out of bounds")))?;
        Ok(slices
            .iter()
            .map(|s| SeqChunkSliceInfo {
                doc_id: s.doc_id as u32,
                doc_offset: s.doc_offset as u32,
                len: s.len as u32,
                global_start: s.global_start as u32,
                flop_weight: BigInt::from(s.flop_weight),
            })
            .collect())
    }

    #[napi]
    pub fn needed_k_token_count(&self, q_rank: u32, k_rank: u32) -> u32 {
        MaskAwareKvClipper::needed_k_token_count(&self.inner, q_rank as usize, k_rank as usize)
            as u32
    }

    #[napi]
    pub fn analyze_kv_clip(&self) -> KvClipStatsInfo {
        let st: KvClipStats = MaskAwareKvClipper::analyze_plan(&self.inner);
        KvClipStatsInfo {
            full_kv_tokens_pair_sum: st.full_kv_tokens_pair_sum as u32,
            clipped_kv_tokens_pair_sum: st.clipped_kv_tokens_pair_sum as u32,
            saved_ratio: st.saved_ratio,
        }
    }

    #[napi]
    pub fn analyze_hierarchical_kv_exchange(
        &self,
        mode: Option<String>,
        ranks_per_node: Option<u32>,
    ) -> Result<HierarchicalExchangeInfo> {
        let rpn = ranks_per_node.unwrap_or(2) as usize;
        let hm = match mode
            .as_deref()
            .unwrap_or("flat")
            .to_ascii_lowercase()
            .as_str()
        {
            "flat" | "flat_all_to_all" => HierarchicalExchangeMode::FlatAllToAll,
            "two_stage" | "node_coalesced" => {
                HierarchicalExchangeMode::TwoStageNodeCoalesced { ranks_per_node: rpn }
            }
            "three_stage" | "nic_striped" => {
                HierarchicalExchangeMode::ThreeStageNicStriped { ranks_per_node: rpn }
            }
            other => {
                return Err(Error::from_reason(format!(
                    "unknown exchange mode '{other}'"
                )))
            }
        };
        let st: HierarchicalExchangeStats =
            HierarchicalKvExchange::analyze_exchange(&self.inner, hm);
        Ok(HierarchicalExchangeInfo {
            flat_inter_node_tokens: st.flat_inter_node_tokens as u32,
            actual_inter_node_tokens: st.actual_inter_node_tokens as u32,
            peak_nic_tokens: st.peak_nic_tokens as u32,
            inter_node_reduction_factor: st.inter_node_reduction_factor,
        })
    }
}

#[napi]
pub fn dist_plan_magisparse_cp(
    doc_lengths: Vec<u32>,
    chunk_size: u32,
    cp_size: u32,
    policy: Option<String>,
    ranks_per_node: Option<u32>,
) -> Result<NativeMagiSparsePlan> {
    NativeMagiSparsePlan::plan(doc_lengths, chunk_size, cp_size, policy, ranks_per_node)
}

#[napi]
pub fn dist_analyze_hierarchical_kv_exchange(
    plan: &NativeMagiSparsePlan,
    mode: Option<String>,
    ranks_per_node: Option<u32>,
) -> Result<HierarchicalExchangeInfo> {
    plan.analyze_hierarchical_kv_exchange(mode, ranks_per_node)
}

/// MagiSparse Context-Parallel sparse attention engine (`synop_dist::MagiSparseCpEngine`).
#[napi]
pub struct NativeMagiSparseCpEngine {
    inner: MagiSparseCpEngine,
}

#[napi]
impl NativeMagiSparseCpEngine {
    #[napi(constructor)]
    pub fn new(
        mesh: &NativeDeviceMesh,
        cp_axis: u32,
        d_r: u32,
        block_tokens: u32,
        top_k_blocks: u32,
    ) -> Result<Self> {
        let inner = MagiSparseCpEngine::new(
            Arc::clone(&mesh.inner),
            cp_axis as usize,
            d_r as usize,
            block_tokens as usize,
            top_k_blocks as usize,
        )
        .map_err(dist_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn block_tokens(&self) -> u32 {
        self.inner.block_tokens as u32
    }

    #[napi(getter)]
    pub fn top_k_blocks(&self) -> u32 {
        self.inner.top_k_blocks as u32
    }
}
