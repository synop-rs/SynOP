//! Classes `134`, `136`, `140` — `PointsToAliasDb` (Memory Alias & WAW/WAR Hazard Verifier),
//! `GuardKey7Layer` & `SymbolicGuardCache` (7-Layer Compiled Graph Cache), and
//! `SynopModelContainer` (Zero-Pickle Standalone AOT Graph + Weight Binary Container).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{
    CompactFloatSpec, CustomQuantId, QuantBlockRegistry, ScalarDType, StorageFormat,
    SynopStorageFormatTag,
};
use synop_hal::DeviceHandle;

use crate::executor::GraphExecutor;
use crate::ir::{IrGraph, IrNode, IrOp, NodeId, ValueId, ValueMeta};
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
            for a_i in 0..vals.len() {
                let va = vals[a_i].0 as usize;
                for b_i in (a_i + 1)..vals.len() {
                    let vb = vals[b_i].0 as usize;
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
        if let Some(hit) = self.entries.read().unwrap().get(&key).cloned() {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let exec = Arc::new(Mutex::new(compile_fn()?));
        self.entries
            .write()
            .unwrap()
            .insert(key, Arc::clone(&exec));
        Ok(exec)
    }

    pub fn invalidate_precision_epoch(&self, old_epoch: u64) -> usize {
        let mut map = self.entries.write().unwrap();
        let before = map.len();
        map.retain(|k, _| k.precision_epoch != old_epoch);
        before - map.len()
    }

    pub fn invalidate_adapter(&self, adapter_tag: u64) -> usize {
        let mut map = self.entries.write().unwrap();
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
        self.entries.read().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ============================================================================
// Class 140: Zero-Pickle Standalone AOT Graph + Weight Container (`SynopModelContainer`)
// ============================================================================

const AOT_MAGIC: &[u8; 8] = b"SYNPAOT1";

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> ComputeResult<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(ComputeError::InvalidArgument("AOT container truncated"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> ComputeResult<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u32(&mut self) -> ComputeResult<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> ComputeResult<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> ComputeResult<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
}

fn encode_act(op: ActivationOp) -> u8 {
    match op {
        ActivationOp::Relu => 0,
        ActivationOp::Gelu => 1,
        ActivationOp::Silu => 2,
        ActivationOp::Sigmoid => 3,
        ActivationOp::Tanh => 4,
        _ => 0,
    }
}

fn decode_act(tag: u8) -> ActivationOp {
    match tag {
        0 => ActivationOp::Relu,
        1 => ActivationOp::Gelu,
        2 => ActivationOp::Silu,
        3 => ActivationOp::Sigmoid,
        4 => ActivationOp::Tanh,
        _ => ActivationOp::Relu,
    }
}

/// Class `140` Zero-Pickle Standalone AOT Container: serializes an optimized [`IrGraph`] +
/// all parameter weights into a self-verifying binary blob (`SYNPAOT1` + 64-bit integrity digest)
/// and reloads it onto ANY target device (CPU or NVIDIA RTX 6000 Ada GPU)!
pub struct SynopModelContainer;

impl SynopModelContainer {
    pub fn save_bytes(graph: &IrGraph, ctx: &ComputeContext) -> ComputeResult<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(AOT_MAGIC);
        push_u32(&mut out, 2); // format version 2: full Layer 0 StorageFormat + split quant scales

        // 1. Values
        push_u32(&mut out, graph.values.len() as u32);
        for v in &graph.values {
            push_u32(&mut out, v.dims.len() as u32);
            for &d in &v.dims {
                push_i64(&mut out, d);
            }
            out.push(v.dtype as u8);
            push_u64(&mut out, v.numel as u64);
            push_u32(&mut out, v.producer.map(|p| p.0 + 1).unwrap_or(0));
        }

        // 2. Nodes
        push_u32(&mut out, graph.nodes.len() as u32);
        for n in &graph.nodes {
            push_u32(&mut out, n.id.0);
            out.push(if n.alive { 1 } else { 0 });
            push_u32(&mut out, n.checkpoint_group.map(|g| g + 1).unwrap_or(0));
            push_u32(&mut out, n.remat_epoch);
            push_u32(&mut out, n.outputs.len() as u32);
            for &o in &n.outputs {
                push_u32(&mut out, o.0);
            }
            match &n.op {
                IrOp::Input { slot } => {
                    out.push(1);
                    push_u32(&mut out, *slot as u32);
                }
                IrOp::Param { param_idx, name } => {
                    out.push(2);
                    push_u32(&mut out, *param_idx as u32);
                    push_u32(&mut out, name.len() as u32);
                    out.extend_from_slice(name.as_bytes());
                }
                IrOp::Add { a, b } => {
                    out.push(3);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Sub { a, b } => {
                    out.push(4);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Mul { a, b } => {
                    out.push(5);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Scale { x, factor_bits } => {
                    out.push(6);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *factor_bits);
                }
                IrOp::Activation { x, op } => {
                    out.push(7);
                    push_u32(&mut out, x.0);
                    out.push(encode_act(*op));
                }
                IrOp::MatMul {
                    a,
                    b,
                    transpose_a,
                    transpose_b,
                } => {
                    out.push(8);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                    out.push(if *transpose_a { 1 } else { 0 });
                    out.push(if *transpose_b { 1 } else { 0 });
                }
                IrOp::AddBias { x, bias, axis } => {
                    out.push(9);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, bias.0);
                    push_u32(&mut out, *axis as u32);
                }
                IrOp::FusedBiasAct { x, bias, axis, op } => {
                    out.push(10);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, bias.0);
                    push_u32(&mut out, *axis as u32);
                    out.push(encode_act(*op));
                }
                IrOp::RmsNorm { x, w, eps_bits } => {
                    out.push(11);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, w.0);
                    push_u32(&mut out, *eps_bits);
                }
                IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
                    out.push(12);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                    push_u32(&mut out, w.0);
                    push_u32(&mut out, *eps_bits);
                }
                IrOp::SwiGlu { gate, up } => {
                    out.push(13);
                    push_u32(&mut out, gate.0);
                    push_u32(&mut out, up.0);
                }
                IrOp::Embedding { table, ids } => {
                    out.push(14);
                    push_u32(&mut out, table.0);
                    push_u32(&mut out, ids.0);
                }
                IrOp::Rope {
                    x,
                    num_heads,
                    head_dim,
                    theta_bits,
                } => {
                    out.push(15);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *num_heads as u32);
                    push_u32(&mut out, *head_dim as u32);
                    push_u32(&mut out, *theta_bits);
                }
                IrOp::CausalSdpa {
                    q,
                    k,
                    v,
                    num_heads,
                    head_dim,
                } => {
                    out.push(16);
                    push_u32(&mut out, q.0);
                    push_u32(&mut out, k.0);
                    push_u32(&mut out, v.0);
                    push_u32(&mut out, *num_heads as u32);
                    push_u32(&mut out, *head_dim as u32);
                }
                IrOp::MseLossGrad { pred, target } => {
                    out.push(17);
                    push_u32(&mut out, pred.0);
                    push_u32(&mut out, target.0);
                }
                IrOp::CrossEntropyLossGrad { logits, targets } => {
                    out.push(18);
                    push_u32(&mut out, logits.0);
                    push_u32(&mut out, targets.0);
                }
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "SynopModelContainer::save_bytes unsupported IrOp variant",
                    ));
                }
            }
        }

        // 3. Inputs & Outputs
        push_u32(&mut out, graph.inputs.len() as u32);
        for &i in &graph.inputs {
            push_u32(&mut out, i.0);
        }
        push_u32(&mut out, graph.outputs.len() as u32);
        for &o in &graph.outputs {
            push_u32(&mut out, o.0);
        }

        // 4. Embedded Param Tensors (raw bytes)
        push_u32(&mut out, graph.params.len() as u32);
        for p in &graph.params {
            let r = p.rank();
            push_u32(&mut out, r as u32);
            for d in &p.dims()[..r] {
                push_i64(&mut out, *d as i64);
            }
            let fmt = p.storage_format();
            push_u32(&mut out, fmt.abi_tag().raw());
            let fmt_payload: u32 = match fmt {
                StorageFormat::Dense(dt) => dt as u32,
                StorageFormat::BlockQuantized(scheme) => scheme as u32,
                StorageFormat::BitPacked1 => 0,
                StorageFormat::CustomFloat(spec) | StorageFormat::PackedSubByte(spec) => spec.raw(),
                StorageFormat::CustomQuant(id) => id.raw() as u32,
            };
            push_u32(&mut out, fmt_payload);
            let raw = p.to_raw_bytes(ctx)?;
            push_u64(&mut out, raw.len() as u64);
            out.extend_from_slice(&raw);
            let scales = p.quant_scales_to_vec(ctx)?;
            push_u32(&mut out, scales.len() as u32);
            for s in scales {
                push_u32(&mut out, s.to_bits());
            }
            if let Some(ts) = p.quant_tensor_scale() {
                out.push(1);
                push_u32(&mut out, ts.to_bits());
            } else {
                out.push(0);
            }
        }

        // 5. Trailing 64-bit integrity checksum
        let checksum = fnv1a_64(&out);
        push_u64(&mut out, checksum);
        Ok(out)
    }

    pub fn load_bytes(bytes: &[u8], target_ctx: &ComputeContext) -> ComputeResult<IrGraph> {
        if bytes.len() < 16 {
            return Err(ComputeError::InvalidArgument("AOT container too small"));
        }
        let payload = &bytes[..bytes.len() - 8];
        let expected_sum = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        if fnv1a_64(payload) != expected_sum {
            return Err(ComputeError::InvalidArgument("AOT container checksum mismatch"));
        }
        let mut cur = Cursor::new(payload);
        if cur.read_bytes(8)? != AOT_MAGIC {
            return Err(ComputeError::InvalidArgument("invalid AOT container magic"));
        }
        let ver = cur.read_u32()?;
        if ver != 1 && ver != 2 {
            return Err(ComputeError::InvalidArgument("unsupported AOT container version"));
        }

        let n_vals = cur.read_u32()? as usize;
        let mut values = Vec::with_capacity(n_vals);
        for _ in 0..n_vals {
            let r = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(r);
            for _ in 0..r {
                dims.push(cur.read_i64()?);
            }
            let dt_raw = cur.read_u8()?;
            let dt = ScalarDType::ALL
                .iter()
                .copied()
                .find(|&d| d as u8 == dt_raw)
                .ok_or(ComputeError::InvalidArgument("invalid ScalarDType in AOT"))?;
            let numel = cur.read_u64()? as usize;
            let prod_raw = cur.read_u32()?;
            let producer = if prod_raw == 0 {
                None
            } else {
                Some(NodeId(prod_raw - 1))
            };
            values.push(ValueMeta {
                dims,
                dtype: dt,
                numel,
                producer,
            });
        }

        let n_nodes = cur.read_u32()? as usize;
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let id = NodeId(cur.read_u32()?);
            let alive = cur.read_u8()? != 0;
            let cg_raw = cur.read_u32()?;
            let checkpoint_group = if cg_raw == 0 { None } else { Some(cg_raw - 1) };
            let remat_epoch = cur.read_u32()?;
            let n_outs = cur.read_u32()? as usize;
            let mut outputs = Vec::with_capacity(n_outs);
            for _ in 0..n_outs {
                outputs.push(ValueId(cur.read_u32()?));
            }
            let op_tag = cur.read_u8()?;
            let op = match op_tag {
                1 => IrOp::Input {
                    slot: cur.read_u32()? as usize,
                },
                2 => {
                    let param_idx = cur.read_u32()? as usize;
                    let slen = cur.read_u32()? as usize;
                    let name = core::str::from_utf8(cur.read_bytes(slen)?)
                        .map_err(|_| ComputeError::InvalidArgument("invalid UTF-8 param name"))?
                        .to_string();
                    IrOp::Param { param_idx, name }
                }
                3 => IrOp::Add {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                4 => IrOp::Sub {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                5 => IrOp::Mul {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                6 => IrOp::Scale {
                    x: ValueId(cur.read_u32()?),
                    factor_bits: cur.read_u32()?,
                },
                7 => IrOp::Activation {
                    x: ValueId(cur.read_u32()?),
                    op: decode_act(cur.read_u8()?),
                },
                8 => IrOp::MatMul {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                    transpose_a: cur.read_u8()? != 0,
                    transpose_b: cur.read_u8()? != 0,
                },
                9 => IrOp::AddBias {
                    x: ValueId(cur.read_u32()?),
                    bias: ValueId(cur.read_u32()?),
                    axis: cur.read_u32()? as usize,
                },
                10 => IrOp::FusedBiasAct {
                    x: ValueId(cur.read_u32()?),
                    bias: ValueId(cur.read_u32()?),
                    axis: cur.read_u32()? as usize,
                    op: decode_act(cur.read_u8()?),
                },
                11 => IrOp::RmsNorm {
                    x: ValueId(cur.read_u32()?),
                    w: ValueId(cur.read_u32()?),
                    eps_bits: cur.read_u32()?,
                },
                12 => IrOp::FusedAddRmsNorm {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                    w: ValueId(cur.read_u32()?),
                    eps_bits: cur.read_u32()?,
                },
                13 => IrOp::SwiGlu {
                    gate: ValueId(cur.read_u32()?),
                    up: ValueId(cur.read_u32()?),
                },
                14 => IrOp::Embedding {
                    table: ValueId(cur.read_u32()?),
                    ids: ValueId(cur.read_u32()?),
                },
                15 => IrOp::Rope {
                    x: ValueId(cur.read_u32()?),
                    num_heads: cur.read_u32()? as usize,
                    head_dim: cur.read_u32()? as usize,
                    theta_bits: cur.read_u32()?,
                },
                16 => IrOp::CausalSdpa {
                    q: ValueId(cur.read_u32()?),
                    k: ValueId(cur.read_u32()?),
                    v: ValueId(cur.read_u32()?),
                    num_heads: cur.read_u32()? as usize,
                    head_dim: cur.read_u32()? as usize,
                },
                17 => IrOp::MseLossGrad {
                    pred: ValueId(cur.read_u32()?),
                    target: ValueId(cur.read_u32()?),
                },
                18 => IrOp::CrossEntropyLossGrad {
                    logits: ValueId(cur.read_u32()?),
                    targets: ValueId(cur.read_u32()?),
                },
                _ => return Err(ComputeError::InvalidArgument("unknown AOT op tag")),
            };
            nodes.push(IrNode {
                id,
                op,
                outputs,
                alive,
                checkpoint_group,
                remat_epoch,
            });
        }

        let n_in = cur.read_u32()? as usize;
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            inputs.push(ValueId(cur.read_u32()?));
        }
        let n_out = cur.read_u32()? as usize;
        let mut outputs = Vec::with_capacity(n_out);
        for _ in 0..n_out {
            outputs.push(ValueId(cur.read_u32()?));
        }

        let n_params = cur.read_u32()? as usize;
        let mut params = Vec::with_capacity(n_params);
        for _ in 0..n_params {
            let r = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(r);
            for _ in 0..r {
                dims.push(cur.read_i64()?);
            }
            if ver == 1 {
                let dt_raw = cur.read_u8()?;
                let dt = ScalarDType::ALL
                    .iter()
                    .copied()
                    .find(|&d| d as u8 == dt_raw)
                    .ok_or(ComputeError::InvalidArgument("invalid param ScalarDType in AOT"))?;
                let blen = cur.read_u64()? as usize;
                let raw = cur.read_bytes(blen)?;
                params.push(DenseTensor::from_raw_bytes(
                    target_ctx,
                    &dims,
                    StorageFormat::Dense(dt),
                    raw,
                )?);
            } else {
                let fmt_tag = cur.read_u32()?;
                let fmt_payload = cur.read_u32()?;
                let fmt = match fmt_tag {
                    SynopStorageFormatTag::DENSE => {
                        let dt = ScalarDType::ALL
                            .iter()
                            .copied()
                            .find(|&d| d as u32 == fmt_payload)
                            .ok_or(ComputeError::InvalidArgument("invalid Dense ScalarDType in AOT v2"))?;
                        StorageFormat::Dense(dt)
                    }
                    SynopStorageFormatTag::BLOCK_QUANTIZED => {
                        let scheme = QuantBlockRegistry::ALL_SCHEMES
                            .iter()
                            .copied()
                            .find(|&s| s as u32 == fmt_payload)
                            .ok_or(ComputeError::InvalidArgument("invalid QuantScheme in AOT v2"))?;
                        StorageFormat::BlockQuantized(scheme)
                    }
                    SynopStorageFormatTag::BIT_PACKED1 => StorageFormat::BitPacked1,
                    SynopStorageFormatTag::CUSTOM_FLOAT => {
                        let spec = CompactFloatSpec::try_from_raw(fmt_payload)
                            .map_err(|_| ComputeError::InvalidArgument("invalid CustomFloat in AOT v2"))?;
                        StorageFormat::CustomFloat(spec)
                    }
                    SynopStorageFormatTag::PACKED_SUBBYTE => {
                        let spec = CompactFloatSpec::try_from_raw(fmt_payload)
                            .map_err(|_| ComputeError::InvalidArgument("invalid PackedSubByte in AOT v2"))?;
                        StorageFormat::PackedSubByte(spec)
                    }
                    SynopStorageFormatTag::CUSTOM_QUANT => {
                        let id = CustomQuantId::from_raw(fmt_payload as u16)
                            .map_err(|_| ComputeError::InvalidArgument("invalid CustomQuantId in AOT v2"))?;
                        StorageFormat::CustomQuant(id)
                    }
                    _ => return Err(ComputeError::InvalidArgument("unknown StorageFormat tag in AOT v2")),
                };
                let blen = cur.read_u64()? as usize;
                let raw = cur.read_bytes(blen)?;
                let n_scales = cur.read_u32()? as usize;
                let mut scales = Vec::with_capacity(n_scales);
                for _ in 0..n_scales {
                    scales.push(f32::from_bits(cur.read_u32()?));
                }
                let has_ts = cur.read_u8()? != 0;
                let tensor_scale = if has_ts {
                    Some(f32::from_bits(cur.read_u32()?))
                } else {
                    None
                };
                params.push(DenseTensor::from_raw_bytes_with_scales(
                    target_ctx,
                    &dims,
                    fmt,
                    raw,
                    &scales,
                    tensor_scale,
                )?);
            }
        }

        Ok(IrGraph {
            values,
            nodes,
            inputs,
            outputs,
            params,
        })
    }
}
