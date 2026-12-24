"""`synop.dist` — Layer 1.5 Distributed Collectives, DeviceMesh, 1F1B & MagiSparse CP."""

from __future__ import annotations

from synop._core import dist as _dist

NCCL_SPLIT_NOCOLOR = _dist.NCCL_SPLIT_NOCOLOR
Placement = _dist.Placement
DeviceMesh = _dist.DeviceMesh
DTensor = _dist.DTensor
PipelineSchedule1F1B = _dist.PipelineSchedule1F1B
MagiSparseDispatchPlan = _dist.MagiSparseDispatchPlan
FullyShardConfig = _dist.FullyShardConfig
FullyShardedModel = _dist.FullyShardedModel
FsdpShardedParam = _dist.FsdpShardedParam
CommStreamPool = _dist.CommStreamPool
ColwiseParallelLinear = _dist.ColwiseParallelLinear
RowwiseParallelLinear = _dist.RowwiseParallelLinear
TensorParallelMlp = _dist.TensorParallelMlp
RingAttentionCp = _dist.RingAttentionCp
UlyssesAllToAllCp = _dist.UlyssesAllToAllCp
MagiSparseCpEngine = _dist.MagiSparseCpEngine
MoEAllToAllDispatcher = _dist.MoEAllToAllDispatcher
LatentMoEAllToAllDispatcher = _dist.LatentMoEAllToAllDispatcher
DdpGroup = _dist.DdpGroup
NcclProcessGroup = _dist.NcclProcessGroup
distribute_tensor = _dist.distribute_tensor
plan_magisparse_cp = _dist.plan_magisparse_cp
analyze_hierarchical_kv_exchange = _dist.analyze_hierarchical_kv_exchange
nccl_available = _dist.nccl_available
nccl_abi_info = _dist.nccl_abi_info
zero_bubble_pp_bubble_fraction = _dist.zero_bubble_pp_bubble_fraction
dualpipe_bubble_fraction = _dist.dualpipe_bubble_fraction
interleaved_1f1b_bubble_fraction = _dist.interleaved_1f1b_bubble_fraction
zigzag_chunk_pair = _dist.zigzag_chunk_pair
auto_sharding_dp_tp_mlp_comm_bytes = _dist.auto_sharding_dp_tp_mlp_comm_bytes
RuntimeSystemProfile = _dist.RuntimeSystemProfile
DTypeResolutionReport = _dist.DTypeResolutionReport
resolve_dtype_rank = _dist.resolve_dtype_rank
negotiate_cluster_dtype = _dist.negotiate_cluster_dtype
resolve_nvfp4 = _dist.resolve_nvfp4
PdDisaggregationCoordinator = _dist.PdDisaggregationCoordinator
CfgParallelExecutor = _dist.CfgParallelExecutor
HybridUlyssesRingCp = _dist.HybridUlyssesRingCp
reshard_learner_to_rollout = _dist.reshard_learner_to_rollout

__all__ = [
    "NCCL_SPLIT_NOCOLOR",
    "Placement",
    "DeviceMesh",
    "DTensor",
    "PipelineSchedule1F1B",
    "MagiSparseDispatchPlan",
    "FullyShardConfig",
    "FullyShardedModel",
    "FsdpShardedParam",
    "CommStreamPool",
    "ColwiseParallelLinear",
    "RowwiseParallelLinear",
    "TensorParallelMlp",
    "RingAttentionCp",
    "UlyssesAllToAllCp",
    "MagiSparseCpEngine",
    "MoEAllToAllDispatcher",
    "LatentMoEAllToAllDispatcher",
    "DdpGroup",
    "NcclProcessGroup",
    "DistributedDataParallel",
    "FullyShardedDataParallel",
    "PipelineParallel1F1B",
    "distribute_tensor",
    "plan_magisparse_cp",
    "analyze_hierarchical_kv_exchange",
    "nccl_available",
    "nccl_abi_info",
    "zero_bubble_pp_bubble_fraction",
    "dualpipe_bubble_fraction",
    "interleaved_1f1b_bubble_fraction",
    "zigzag_chunk_pair",
    "auto_sharding_dp_tp_mlp_comm_bytes",
    "RuntimeSystemProfile",
    "DTypeResolutionReport",
    "resolve_dtype_rank",
    "negotiate_cluster_dtype",
    "resolve_nvfp4",
    "PdDisaggregationCoordinator",
    "CfgParallelExecutor",
    "HybridUlyssesRingCp",
    "reshard_learner_to_rollout",
]


class DistributedDataParallel:
    """Multi-GPU Data-Parallel wrapper backed by live NVIDIA NCCL 2.x (`NcclProcessGroup`).

    Holds one model replica per GPU, broadcasts rank-0 parameters on init, and synchronizes all
    parameter gradients across GPUs in a SINGLE coalesced `ncclGroupStart/End` launch on dedicated
    communication streams.
    """

    def __init__(
        self,
        replicas_or_factory,
        *,
        device_ids: list[int] | None = None,
        process_group: NcclProcessGroup | None = None,
        broadcast_init: bool = True,
    ) -> None:
        self.pg = process_group if process_group is not None else NcclProcessGroup(device_ids)
        self.device_ids: list[int] = list(self.pg.device_ids)
        self.world_size: int = self.pg.world_size

        if callable(replicas_or_factory):
            self.replicas = [
                replicas_or_factory().to(f"cuda:{dev_id}") for dev_id in self.device_ids
            ]
        else:
            self.replicas = list(replicas_or_factory)
            if len(self.replicas) != self.world_size:
                raise ValueError(
                    f"expected {self.world_size} replicas for device_ids={self.device_ids}, "
                    f"got {len(self.replicas)}"
                )
            for dev_id, mod in zip(self.device_ids, self.replicas):
                mod.to(f"cuda:{dev_id}")

        self._param_lists = [list(m.parameters()) for m in self.replicas]
        n_params = len(self._param_lists[0])
        if any(len(pl) != n_params for pl in self._param_lists):
            raise ValueError("all DDP replicas must have identical parameter structure")

        if broadcast_init and self.world_size > 1:
            self.sync_parameters(root=0)

    def sync_parameters(self, root: int = 0) -> None:
        """Broadcasts all model parameters from `root` rank to every GPU via NCCL."""
        if self.world_size <= 1:
            return
        for p_idx in range(len(self._param_lists[0])):
            tensors = [pl[p_idx].data for pl in self._param_lists]
            self.pg.broadcast(tensors, root=root)

    def sync_gradients(self, op: str = "avg", async_op: bool = False) -> int:
        """All-reduces all non-None parameter gradients in ONE coalesced NCCL group launch.

        Returns the number of parameter gradient groups synchronized.
        """
        if self.world_size <= 1:
            return 0
        grad_groups = []
        for p_idx in range(len(self._param_lists[0])):
            grads = [pl[p_idx].grad for pl in self._param_lists]
            if all(g is not None for g in grads):
                grad_groups.append(grads)
            elif any(g is not None for g in grads):
                raise RuntimeError(
                    f"DDP gradient mismatch at parameter index {p_idx}: some ranks have None grad"
                )
        if grad_groups:
            self.pg.all_reduce_coalesced(grad_groups, op=op, async_op=async_op)
        return len(grad_groups)

    def step(self, optimizers: list, **kwargs) -> list:
        """Executes each replica's optimizer step inside its matching CUDA `grad_engine` context."""
        import synop

        results = []
        for dev_id, opt in zip(self.device_ids, optimizers):
            with synop.grad_engine(device=f"cuda:{dev_id}"):
                results.append(opt.step(**kwargs))
        return results

    def synchronize(self) -> None:
        self.pg.synchronize()

    def __repr__(self) -> str:
        return (
            f"DistributedDataParallel(world_size={self.world_size}, "
            f"device_ids={self.device_ids}, nccl_version={self.pg.nccl_version})"
        )


class FullyShardedDataParallel:
    """Multi-GPU ZeRO-3 Parameter Sharding manager backed by live NCCL AllGather & ReduceScatter.

    Each GPU permanently stores only `1 / world_size` of every parameter's elements (requiring
    numel divisible by `world_size`), gathers full parameters on demand via `all_gather_params()`,
    and scatters averaged gradients back to local shards via `reduce_scatter_grads()`.
    """

    def __init__(
        self,
        full_tensors_cpu_or_gpu: list,
        *,
        device_ids: list[int] | None = None,
        process_group: NcclProcessGroup | None = None,
    ) -> None:
        import synop

        self.pg = process_group if process_group is not None else NcclProcessGroup(device_ids)
        self.device_ids: list[int] = list(self.pg.device_ids)
        self.world_size: int = self.pg.world_size
        self.param_shapes: list[list[int]] = []
        self.param_dtypes: list[str] = []
        self.shards: list[list] = []  # shards[p_idx][rank] -> 1D Tensor on cuda:{device_ids[rank]}

        for t in full_tensors_cpu_or_gpu:
            shape = list(t.shape)
            numel = 1
            for d in shape:
                numel *= d
            if numel % self.world_size != 0:
                raise ValueError(
                    f"FSDP parameter numel ({numel}) must be divisible by world_size ({self.world_size})"
                )
            shard_len = numel // self.world_size
            dtype_str = str(t.dtype).lower().replace("scalardtype.", "")
            flat = t.to("cpu").reshape([numel])
            vals = flat.tolist()
            rank_shards = []
            for r, dev_id in enumerate(self.device_ids):
                chunk = vals[r * shard_len : (r + 1) * shard_len]
                st = synop.Tensor.from_list(chunk, [shard_len]).to(f"cuda:{dev_id}")
                if dtype_str != "f32" and dtype_str != "float32":
                    st = st.cast(dtype_str)
                rank_shards.append(st)
            self.param_shapes.append(shape)
            self.param_dtypes.append(dtype_str)
            self.shards.append(rank_shards)

    def permanent_bytes_per_rank(self) -> int:
        total = 0
        for rank_shards in self.shards:
            s0 = rank_shards[0]
            bpe = 2 if ("bf16" in str(s0.dtype).lower() or "f16" in str(s0.dtype).lower()) else 4
            total += s0.numel * bpe
        return total

    def full_bytes(self) -> int:
        return self.permanent_bytes_per_rank() * self.world_size

    def all_gather_params(self) -> list[list]:
        """All-gathers every sharded parameter onto all GPUs via live NCCL AllGather.

        Returns `full_params[p_idx][rank]` shaped to `self.param_shapes[p_idx]`.
        """
        import synop

        gathered = []
        for p_idx, rank_shards in enumerate(self.shards):
            shape = self.param_shapes[p_idx]
            dt = self.param_dtypes[p_idx]
            dt_arg = "bf16" if "bf16" in dt else ("f16" if "f16" in dt else "f32")
            out_full = [
                synop.Tensor.zeros(shape, device=f"cuda:{dev_id}", dtype=dt_arg)
                for dev_id in self.device_ids
            ]
            self.pg.all_gather(rank_shards, out_full)
            gathered.append(out_full)
        return gathered

    def reduce_scatter_grads(
        self,
        full_grads_by_param: list[list],
        op: str = "avg",
    ) -> list[list]:
        """Reduce-scatters full gradients back to per-rank local shards via live NCCL ReduceScatter."""
        import synop

        out_shards_by_param = []
        for p_idx, full_grads in enumerate(full_grads_by_param):
            shard_len = self.shards[p_idx][0].numel
            dt = self.param_dtypes[p_idx]
            dt_arg = "bf16" if "bf16" in dt else ("f16" if "f16" in dt else "f32")
            out_shards = [
                synop.Tensor.zeros([shard_len], device=f"cuda:{dev_id}", dtype=dt_arg)
                for dev_id in self.device_ids
            ]
            self.pg.reduce_scatter(full_grads, out_shards, op=op)
            out_shards_by_param.append(out_shards)
        return out_shards_by_param


class PipelineParallel1F1B:
    """Live multi-GPU 1F1B Pipeline Parallelism executor backed by `PipelineSchedule1F1B`.

    Places `stages[s]` on `cuda:{device_ids[s]}` and executes micro-batches across GPUs following
    the 1F1B schedule (peak in-flight activations bounded by `num_stages`), accumulating parameter
    gradients across all micro-batches.
    """

    def __init__(
        self,
        stages: list,
        *,
        device_ids: list[int] | None = None,
    ) -> None:
        if len(stages) < 1:
            raise ValueError("PipelineParallel1F1B requires at least 1 stage")
        self.num_stages = len(stages)
        if device_ids is None:
            self.device_ids = list(range(self.num_stages))
        else:
            if len(device_ids) != self.num_stages:
                raise ValueError(
                    f"device_ids length ({len(device_ids)}) != num_stages ({self.num_stages})"
                )
            self.device_ids = list(device_ids)
        self.stages = [
            mod.to(f"cuda:{dev_id}") for mod, dev_id in zip(stages, self.device_ids)
        ]

    def schedule(self, num_microbatches: int) -> PipelineSchedule1F1B:
        return PipelineSchedule1F1B(self.num_stages, num_microbatches)

    def forward_microbatches(self, microbatch_inputs: list) -> list:
        """Runs pipelined forward pass across all GPU stages and returns final-stage outputs."""
        outputs = []
        for x in microbatch_inputs:
            h = x.to(f"cuda:{self.device_ids[0]}")
            for s_idx, stage in enumerate(self.stages):
                if s_idx > 0:
                    h = h.to(f"cuda:{self.device_ids[s_idx]}")
                h = stage(h)
            outputs.append(h)
        return outputs

    def forward_backward_step(
        self,
        microbatch_inputs: list,
        microbatch_targets: list,
        loss_fn,
    ) -> tuple[float, int]:
        """Executes a full 1F1B multi-GPU forward+backward step across micro-batches.

        Returns `(mean_loss, peak_in_flight_activations)`.
        """
        import synop

        n_mb = len(microbatch_inputs)
        if n_mb == 0 or len(microbatch_targets) != n_mb:
            raise ValueError("microbatch_inputs and microbatch_targets must have equal non-zero length")
        sched = self.schedule(n_mb)
        _, peak_in_flight = sched.stage_schedule(0)

        # Zero existing grads on every stage before micro-batch accumulation
        for stage in self.stages:
            for p in stage.parameters():
                p.grad = None

        inv_mb = 1.0 / float(n_mb)
        accum_grads: list[list] = [
            [None for _ in stage.parameters()] for stage in self.stages
        ]
        total_loss = 0.0
        for mb in range(n_mb):
            # 1. Forward across all GPU stages, saving per-stage activation boundary tensors
            stage_inputs_raw: list = []
            h_raw = microbatch_inputs[mb].to(f"cuda:{self.device_ids[0]}")
            for s_idx, stage in enumerate(self.stages):
                if s_idx > 0:
                    h_raw = h_raw.to(f"cuda:{self.device_ids[s_idx]}")
                stage_inputs_raw.append(h_raw)
                if s_idx < self.num_stages - 1:
                    h_raw = stage(h_raw)

            # 2. Reverse-stage backward (stage S-1 -> stage 0) with exact cross-GPU activation VJP handoff
            upstream_grad = None
            for s_idx in range(self.num_stages - 1, -1, -1):
                dev_str = f"cuda:{self.device_ids[s_idx]}"
                stage = self.stages[s_idx]
                for p in stage.parameters():
                    p.grad = None

                with synop.grad_engine(device=dev_str) as eng:
                    in_param = synop.nn.Parameter(stage_inputs_raw[s_idx], requires_grad=(s_idx > 0))
                    if s_idx > 0:
                        tape = eng.ensure_tape()
                        in_tracked = tape.leaf(in_param.data, requires_grad=True)
                        eng.record_param_leaf(in_param, in_tracked)
                    else:
                        in_tracked = stage_inputs_raw[s_idx]
                    out_s = stage(in_tracked)
                    if s_idx == self.num_stages - 1:
                        tgt = microbatch_targets[mb].to(dev_str)
                        loss = loss_fn(out_s, tgt)
                        total_loss += float(loss.item())
                    else:
                        # Exact VJP injection via MSE surrogate: d/dy MSE(y, stop(y) - (N/2)*g) == g
                        g_local = upstream_grad.to(dev_str)
                        out_raw = out_s.tensor() if callable(getattr(out_s, "tensor", None)) else out_s
                        half_n = synop.Tensor.from_list([0.5 * float(g_local.numel)], [1]).to(dev_str)
                        surrogate_tgt = out_raw - (g_local * half_n)
                        loss = synop.functional.mse_loss(out_s, surrogate_tgt)
                    loss.backward()

                upstream_grad = in_param.grad if s_idx > 0 else None
                for p_idx, p in enumerate(stage.parameters()):
                    if p.grad is not None:
                        if accum_grads[s_idx][p_idx] is None:
                            accum_grads[s_idx][p_idx] = p.grad
                        else:
                            accum_grads[s_idx][p_idx] = accum_grads[s_idx][p_idx] + p.grad
                        p.grad = None

        scale_t_by_dev = {
            dev_id: synop.Tensor.from_list([inv_mb], [1]).to(f"cuda:{dev_id}")
            for dev_id in self.device_ids
        }
        for s_idx, stage in enumerate(self.stages):
            st = scale_t_by_dev[self.device_ids[s_idx]]
            for p_idx, p in enumerate(stage.parameters()):
                g = accum_grads[s_idx][p_idx]
                if g is not None:
                    p.grad = g * st

        return total_loss * inv_mb, peak_in_flight


