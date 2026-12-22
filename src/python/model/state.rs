//! Submodule `model::state` (split verbatim from `model.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_model::{
    AdapterLayerWeights,
    AdapterWeightSpec,
    AttnDescaleGranularity,
    CalibrationStatsSlot,
    ControlWindowSlot,
    DenoisingTrajectorySlot,
    DiscreteDiffusionStateSlot,
    KvCachePrecisionSpec,
    ModalityCodecRegistry,
    ModelStateSlot,
    ModelStateSlotKind,
    ParamPathId,
    PrecisionMapManager,
    PrecisionScope,
    QatStePolicy,
    ScalingType,
    SpikingStateSlot,
    StateBank,
    StateEpochStamp,
    StateForkPolicy,
    StateSlotId,
    StateSlotKey,
    SurrogateKind,
    WeightSourceRegistry,
    WorldLatentSlot,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::foundation::{PyDType, PyStorageFormat};

use super::{model_err, parse_net_role};

#[pyfunction]
pub(super) fn precision_scope_from_dtype<'py>(
    py: Python<'py>,
    forward_dtype: &PyDType,
) -> PyResult<Bound<'py, PyDict>> {
    let sc = PrecisionScope::from_layer0_policy(forward_dtype.inner);
    let d = PyDict::new(py);
    d.set_item("forward_dtype", sc.forward_dtype.canonical_name())?;
    d.set_item("backward_dtype", sc.backward_dtype.canonical_name())?;
    d.set_item("accum_dtype", sc.accum_dtype.canonical_name())?;
    d.set_item("norm_accum_dtype", sc.norm_accum_dtype.canonical_name())?;
    d.set_item("softmax_accum_dtype", sc.softmax_accum_dtype.canonical_name())?;
    d.set_item("residual_dtype", sc.residual_dtype.canonical_name())?;
    d.set_item("allow_tf32", sc.allow_tf32)?;
    d.set_item("allow_fp8_gemm", sc.allow_fp8_gemm)?;
    Ok(d)
}

#[pyclass(name = "PrecisionMapManager")]
pub struct PyPrecisionMapManager {
    pub(super) inner: PrecisionMapManager,
}

#[pymethods]
impl PyPrecisionMapManager {
    #[getter]
    fn guard_epoch(&self) -> u64 {
        self.inner.guard_epoch()
    }

    #[pyo3(signature = (path_index, role="backbone"))]
    fn resolve_path<'py>(
        &self,
        py: Python<'py>,
        path_index: usize,
        role: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let r = parse_net_role(role)?;
        let e = self.inner.resolve_4domain(r, pid).map_err(model_err)?;
        let d = PyDict::new(py);
        d.set_item("weight_format", PyStorageFormat { inner: e.weight_format })?;
        d.set_item("forward_dtype", e.activation_scope.forward_dtype.canonical_name())?;
        d.set_item("accum_dtype", e.activation_scope.accum_dtype.canonical_name())?;
        d.set_item("fp32_coord_pinned", e.fp32_coord_pinned)?;
        Ok(d)
    }
}

#[pyclass(name = "ModelStateContainer")]
pub struct PyModelStateContainer {
    pub(crate) inner: StateBank,
}

#[pymethods]
impl PyModelStateContainer {
    #[getter]
    fn slot_count(&self) -> usize { self.inner.len() }

    #[getter]
    fn epoch(&self) -> u64 {
        let st: StateEpochStamp = self.inner.stamp();
        st.epoch
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.inner.stamp().generation
    }

    fn advance_epoch(&mut self, expected_epoch: u64) -> PyResult<u64> {
        self.inner.advance_epoch(expected_epoch).map_err(model_err)
    }

    #[pyo3(signature = (role, slot_id, membrane_potential))]
    fn insert_spiking(
        &mut self,
        role: &str,
        slot_id: u32,
        membrane_potential: &PyTensor,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = SpikingStateSlot::new(membrane_potential.inner.clone(), None).map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::Spiking);
        self.inner
            .insert_slot(key, ModelStateSlot::Spiking(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, latent_z, world_step=0))]
    fn insert_world_latent(
        &mut self,
        role: &str,
        slot_id: u32,
        latent_z: &PyTensor,
        world_step: u64,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = WorldLatentSlot::new(latent_z.inner.clone(), None, None, world_step);
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::WorldLatent);
        self.inner
            .insert_slot(key, ModelStateSlot::WorldLatent(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, obs_window, action_chunk, control_hz=50, tick=0))]
    fn insert_control_window(
        &mut self,
        role: &str,
        slot_id: u32,
        obs_window: &PyTensor,
        action_chunk: &PyTensor,
        control_hz: u32,
        tick: u64,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = ControlWindowSlot::new(
            obs_window.inner.clone(),
            action_chunk.inner.clone(),
            None,
            control_hz,
            tick,
        )
        .map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::ControlWindow);
        self.inner
            .insert_slot(key, ModelStateSlot::ControlWindow(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, noisy_latent, total_steps=10))]
    fn insert_denoising_trajectory(
        &mut self,
        role: &str,
        slot_id: u32,
        noisy_latent: &PyTensor,
        total_steps: u32,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = DenoisingTrajectorySlot::new(noisy_latent.inner.clone(), total_steps)
            .map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::DenoisingTrajectory);
        self.inner
            .insert_slot(key, ModelStateSlot::DenoisingTrajectory(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, prompt_tokens, gen_len=8, mask_token_id=0, total_steps=4))]
    fn insert_discrete_diffusion(
        &mut self,
        role: &str,
        slot_id: u32,
        prompt_tokens: Vec<u32>,
        gen_len: usize,
        mask_token_id: u32,
        total_steps: u32,
    ) -> PyResult<usize> {
        let ctx = cpu_ctx()?;
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = DiscreteDiffusionStateSlot::new(
            &prompt_tokens,
            gen_len,
            mask_token_id,
            total_steps,
            ctx.device().handle(),
        )
        .map_err(model_err)?;
        let rem = slot.remaining_masks();
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::DiscreteDiffusion);
        self.inner
            .insert_slot(key, ModelStateSlot::DiscreteDiffusion(slot))
            .map_err(model_err)?;
        Ok(rem)
    }

    #[pyo3(signature = (role, slot_id, amax_tensor))]
    fn insert_calibration_stats(
        &mut self,
        role: &str,
        slot_id: u32,
        amax_tensor: &PyTensor,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = CalibrationStatsSlot::from_fp8_amax(amax_tensor.inner.clone());
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::CalibrationAndStats);
        self.inner
            .insert_slot(key, ModelStateSlot::CalibrationAndStats(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (deep=false))]
    fn fork_branch(&self, deep: bool) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let policy = if deep {
            StateForkPolicy::DeepDetachSequence
        } else {
            StateForkPolicy::ZeroCopyCowAll
        };
        let forked = self
            .inner
            .fork_branch(policy, if deep { Some(&ctx) } else { None })
            .map_err(model_err)?;
        Ok(Self { inner: forked })
    }
}

#[pyclass(name = "AdapterLayerWeights")]
pub struct PyAdapterLayerWeights {
    pub(super) inner: AdapterLayerWeights,
}

#[pymethods]
impl PyAdapterLayerWeights {
    #[staticmethod]
    #[pyo3(signature = (path_index, lora_a, lora_b, rank, alpha=16.0))]
    fn lora(
        path_index: usize,
        lora_a: &PyTensor,
        lora_b: &PyTensor,
        rank: u16,
        alpha: f32,
    ) -> PyResult<Self> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let in_f = lora_a.inner.dims()[1] as u32;
        let out_f = lora_b.inner.dims()[0] as u32;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank,
            in_f,
            out_f,
            alpha,
            synop_dtype::ScalarDType::F32,
        );
        let inner = AdapterLayerWeights::new_lora(spec, lora_a.inner.clone(), lora_b.inner.clone())
            .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (path_index, vector, alpha=1.0))]
    fn steering(path_index: usize, vector: &PyTensor, alpha: f32) -> PyResult<Self> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let out_f = vector.inner.dims()[0] as u32;
        let spec = AdapterWeightSpec::steering(pid, out_f, alpha, synop_dtype::ScalarDType::F32);
        let inner = AdapterLayerWeights::new_steering(spec, vector.inner.clone())
            .map_err(model_err)?;
        Ok(Self { inner })
    }

    /// Composes the LoRA/DoRA/Steering adapter onto a frozen base weight tensor without mutating it.
    fn apply(&self, base_weight: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .compose_onto_base(&ctx, &base_weight.inner)
            .map_err(model_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyfunction]
pub(super) fn all_quant_recipe_presets() -> Vec<&'static str> {
    vec![
        "fp32_strict",
        "mixed_bf16",
        "mixed_fp16",
        "fp8_delayed_e4m3",
        "fp8_blockwise_1x128",
        "ocp_mxfp8_e4m3",
        "ocp_mxfp4_e2m1",
        "nvfp4_two_level",
        "gguf_q4_k",
        "gguf_q8_0",
        "awq_int4_group128",
        "gptq_int4_group128",
        "nf4_double_quant",
        "bitnet_158_ternary",
    ]
}

#[pyclass(name = "QatStePolicy", frozen)]
#[derive(Clone, Copy)]
pub struct PyQatStePolicy {
    inner: QatStePolicy,
}

#[pymethods]
impl PyQatStePolicy {
    #[new]
    #[pyo3(signature = (dual_axis=false, stochastic_bwd_rounding=false, clamp_grad_outside_range=true))]
    fn new(dual_axis: bool, stochastic_bwd_rounding: bool, clamp_grad_outside_range: bool) -> Self {
        let _ = WeightSourceRegistry::with_builtins();
        let _ = ModalityCodecRegistry::new();
        Self {
            inner: QatStePolicy {
                surrogate: SurrogateKind::StraightThrough,
                mode: if dual_axis {
                    QatStePolicy::MODE_DUAL_AXIS_STE
                } else {
                    QatStePolicy::MODE_WEIGHT_ONLY_STE
                },
                stochastic_bwd_rounding,
                clamp_grad_outside_range,
                _pad: 0,
            },
        }
    }

    #[getter]
    fn is_dual_axis(&self) -> bool {
        self.inner.mode == QatStePolicy::MODE_DUAL_AXIS_STE
    }

    #[getter]
    fn stochastic_bwd_rounding(&self) -> bool {
        self.inner.stochastic_bwd_rounding
    }

    #[getter]
    fn clamp_grad_outside_range(&self) -> bool {
        self.inner.clamp_grad_outside_range
    }
}

/// Wave 7 Batch 7D: KV-cache quantization & descale granularity descriptor (`synop_model::KvCachePrecisionSpec`).
#[pyclass(name = "KvCachePrecisionSpec", frozen)]
#[derive(Clone, Copy)]
pub struct PyKvCachePrecisionSpec {
    inner: KvCachePrecisionSpec,
}

#[pymethods]
impl PyKvCachePrecisionSpec {
    #[new]
    #[pyo3(signature = (k_dtype, v_dtype, scale_dtype=None, descale_granularity="per_head", k_scaling="per_channel", v_scaling="per_channel", allow_fp8_qk_gemm=false, force_fp32_softmax_lse=true, quant_group_size=128))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        k_dtype: &PyDType,
        v_dtype: &PyDType,
        scale_dtype: Option<&PyDType>,
        descale_granularity: &str,
        k_scaling: &str,
        v_scaling: &str,
        allow_fp8_qk_gemm: bool,
        force_fp32_softmax_lse: bool,
        quant_group_size: u16,
    ) -> PyResult<Self> {
        let dg = match descale_granularity.to_ascii_lowercase().as_str() {
            "none" => AttnDescaleGranularity::None,
            "per_tensor" => AttnDescaleGranularity::PerTensor,
            "per_layer" => AttnDescaleGranularity::PerLayer,
            "per_head" => AttnDescaleGranularity::PerHead,
            "per_token" => AttnDescaleGranularity::PerToken,
            "per_page" => AttnDescaleGranularity::PerPage,
            "per_head_and_page" => AttnDescaleGranularity::PerHeadAndPage,
            other => return Err(PyValueError::new_err(format!("unknown AttnDescaleGranularity '{other}'"))),
        };
        let parse_scaling = |s: &str| -> PyResult<ScalingType> {
            match s.to_ascii_lowercase().as_str() {
                "none" => Ok(ScalingType::None),
                "per_tensor" => Ok(ScalingType::PerTensor),
                "per_channel" => Ok(ScalingType::PerChannel),
                "block1x128" => Ok(ScalingType::Block1x128),
                "ocp_microscaling32" | "mxfp" => Ok(ScalingType::OcpMicroscaling32),
                "nvfp4" | "nvfp4_two_level16" => Ok(ScalingType::Nvfp4TwoLevel16),
                "delayed_amax" => Ok(ScalingType::DelayedAmax),
                other => Err(PyValueError::new_err(format!("unknown ScalingType '{other}'"))),
            }
        };
        let inner = KvCachePrecisionSpec {
            k_dtype: k_dtype.inner,
            v_dtype: v_dtype.inner,
            scale_dtype: scale_dtype.map_or(synop_dtype::ScalarDType::F32, |d| d.inner),
            descale_granularity: dg,
            k_scaling: parse_scaling(k_scaling)?,
            v_scaling: parse_scaling(v_scaling)?,
            allow_fp8_qk_gemm,
            force_fp32_softmax_lse,
            quant_group_size,
            _pad: [0; 2],
        };
        Ok(Self { inner })
    }

    fn validate(&self) -> PyResult<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[getter]
    fn k_dtype(&self) -> String { format!("{:?}", self.inner.k_dtype) }
    #[getter]
    fn v_dtype(&self) -> String { format!("{:?}", self.inner.v_dtype) }
    #[getter]
    fn quant_group_size(&self) -> u16 { self.inner.quant_group_size }
}
