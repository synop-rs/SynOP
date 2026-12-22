use core::ffi::c_char;
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::DenseTensor;
use synop_model::{
    AdapterBank, ArchitectureRegistry, BoundModelRuntime, GgufWeightSource, HfConfig,
    ModelExecutor, ModelStateContainer, NetRegistry, NetRole, PrecisionMapManager,
    SafetensorsWeightSource, WeightBufferBinder, WeightSource,
};
use synop_nn::TensorPacket;

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    SynopModelAdapterBankHandle, SynopModelArchRegistryHandle, SynopModelBoundRuntimeHandle,
    SynopModelBuiltArchHandle, SynopModelCardInfo, SynopModelHfConfigHandle,
    SynopModelHfConfigInfo, SynopModelPrecisionManagerHandle, SynopModelStateContainerHandle,
    SynopModelTopologyInfo, SynopModelWeightBankHandle, SynopModelWeightSourceInfo, copy_str_buf,
    map_model_err, optional_cstr, parse_net_role, parse_quant_preset, require_cstr, write_cstr_buf,
};

// ============================================================================
// 1. HfConfig & ArchitectureRegistry & BuiltArchitecture
// ============================================================================

/// Parses a HuggingFace `config.json` string into a `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_from_json(
    json_cstr: *const c_char,
    out_handle: *mut *mut SynopModelHfConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = HfConfig::from_json_str(json).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelHfConfigHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelHfConfigHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_hf_config_free(handle: *mut SynopModelHfConfigHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_hf_config_from_json`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Reads fixed metadata fields from `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_info(
    handle: *const SynopModelHfConfigHandle,
    out_info: *mut SynopModelHfConfigInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let c = &h.inner;
        *out = SynopModelHfConfigInfo {
            rope_theta: f64::from(c.rope_theta),
            rms_norm_eps: f64::from(c.rms_norm_eps),
            vocab_size: c.vocab_size as u32,
            hidden_size: c.hidden_size as u32,
            intermediate_size: c.intermediate_size as u32,
            num_hidden_layers: c.num_hidden_layers as u32,
            num_attention_heads: c.num_attention_heads as u32,
            num_key_value_heads: c.num_key_value_heads as u32,
            architectures_count: c.architectures.len() as u32,
            _pad0: 0,
            model_type: copy_str_buf::<64>(&c.model_type),
        };
        Ok(())
    })
}

/// Writes the architecture class name at `index` from `HfConfig::architectures`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_architecture_at(
    handle: *const SynopModelHfConfigHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let arch = h.inner.architectures.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "architecture index {index} out of range (len={})",
                    h.inner.architectures.len()
                ),
            )
        })?;
        write_cstr_buf(arch, out_buf, cap, out_len)
    })
}

/// Creates an `ArchitectureRegistry` pre-loaded with all 31 built-in model families.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_with_builtins(
    out_handle: *mut *mut SynopModelArchRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ArchitectureRegistry::with_builtin_recipes();
        *out_slot = Box::into_raw(Box::new(SynopModelArchRegistryHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelArchRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_free(handle: *mut SynopModelArchRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_arch_registry_with_builtins`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of registered architecture recipes.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_recipe_count(
    handle: *const SynopModelArchRegistryHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.recipe_count() as u32;
        Ok(())
    })
}

/// Checks whether `model_type_cstr` is supported by a recipe in the registry.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_supports_model_type(
    handle: *const SynopModelArchRegistryHandle,
    model_type_cstr: *const c_char,
    out_supported: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let model_type = require_cstr(model_type_cstr, "model_type_cstr")?;
        let out = require_non_null_mut(out_supported, "out_supported")?;
        let json = format!(r#"{{"model_type":"{model_type}"}}"#);
        *out = HfConfig::from_json_str(&json)
            .ok()
            .and_then(|cfg| h.inner.find_for(&cfg))
            .is_some();
        Ok(())
    })
}

/// Builds a `BuiltArchitecture` directly from a HuggingFace `config.json` string.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_build_from_json(
    handle: *const SynopModelArchRegistryHandle,
    config_json_cstr: *const c_char,
    seed: u64,
    out_built: *mut *mut SynopModelBuiltArchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let config_json = require_cstr(config_json_cstr, "config_json_cstr")?;
        let out_slot = require_non_null_mut(out_built, "out_built")?;
        let ctx = cpu_ctx()?;
        let built = h
            .inner
            .build_from_json(&ctx, config_json, seed)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBuiltArchHandle { inner: built }));
        Ok(())
    })
}

/// Builds a `BuiltArchitecture` from a parsed `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_build_from_config(
    handle: *const SynopModelArchRegistryHandle,
    cfg: *const SynopModelHfConfigHandle,
    seed: u64,
    out_built: *mut *mut SynopModelBuiltArchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_built, "out_built")?;
        let ctx = cpu_ctx()?;
        let built = h
            .inner
            .build_from_config(&ctx, &c.inner, seed)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBuiltArchHandle { inner: built }));
        Ok(())
    })
}

/// Frees a `SynopModelBuiltArchHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_built_arch_free(handle: *mut SynopModelBuiltArchHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_arch_registry_build_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the built architecture's recipe family name into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_family_name(
    handle: *const SynopModelBuiltArchHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.family_name, out_buf, cap, out_len)
    })
}

/// Writes the built architecture's HuggingFace `model_type` string into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_model_type(
    handle: *const SynopModelBuiltArchHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.model_type, out_buf, cap, out_len)
    })
}

/// Populates `SynopModelCardInfo` from a built architecture's `ModelCard` and `ModelConfig`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_card(
    handle: *const SynopModelBuiltArchHandle,
    out_card: *mut SynopModelCardInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_card, "out_card")?;
        let c = h.inner.instance.card();
        let cfg = h.inner.instance.config();
        *out = SynopModelCardInfo {
            parameter_count_total: c.parameter_count_total,
            parameter_count_tied_unique: c.parameter_count_tied_unique,
            topology_fingerprint: c.topology_fingerprint,
            capabilities_bits: u64::from(cfg.capabilities.0),
            vocab_size: c.vocab_size,
            max_context_len: c.max_context_len,
            runtime_slot_count: c.runtime_slot_count,
            _pad0: 0,
            model_id: copy_str_buf::<96>(&c.model_id),
            arch_family: copy_str_buf::<64>(&format!("{:?}", c.arch_family)),
        };
        Ok(())
    })
}

/// Populates `SynopModelTopologyInfo` inspecting subnets, params, edges, and port bindings.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_topology(
    handle: *const SynopModelBuiltArchHandle,
    out_topology: *mut SynopModelTopologyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_topology, "out_topology")?;
        let reg = h.inner.instance.registry();
        let card = h.inner.instance.card();
        *out = SynopModelTopologyInfo {
            role_capabilities_bits: u64::from(card.capabilities.0),
            subnet_count: reg.subnets().len() as u32,
            param_count: reg.path_registry().params().len() as u32,
            edge_count: reg.edges().len() as u32,
            port_binding_count: reg.port_bindings().len() as u32,
            model_id: copy_str_buf::<96>(&card.model_id),
        };
        Ok(())
    })
}

/// Writes the local parameter path at `index` in `unified_paths()` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_param_path_at(
    handle: *const SynopModelBuiltArchHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let params = h.inner.instance.unified_paths().params();
        let p = params.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", params.len()),
            )
        })?;
        write_cstr_buf(&p.local_path, out_buf, cap, out_len)
    })
}

/// Writes the canonical parameter path at `index` in `registry().path_registry()` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_canonical_param_path_at(
    handle: *const SynopModelBuiltArchHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let params = h.inner.instance.registry().path_registry().params();
        let p = params.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "canonical param index {index} out of range (len={})",
                    params.len()
                ),
            )
        })?;
        write_cstr_buf(&p.canonical_path, out_buf, cap, out_len)
    })
}

/// Maps a HuggingFace checkpoint key to its SynOP canonical path using the built architecture's `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_map_hf_key(
    handle: *const SynopModelBuiltArchHandle,
    hf_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hf_key = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.key_mapper.map_hf_to_synop(hf_key) {
            Some(mapped) => {
                *found_ref = true;
                write_cstr_buf(&mapped, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Executes a forward pass through the built architecture's multi-subnet DAG via `ModelExecutor`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_forward(
    handle: *const SynopModelBuiltArchHandle,
    input_tensor: *const SynopTensorHandle,
    entry_role_cstr: *const c_char,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(input_tensor, "input_tensor")?;
        let role_name = optional_cstr(entry_role_cstr, "entry_role_cstr")?.unwrap_or("backbone");
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let role = parse_net_role(role_name)?;
        let mut init = BTreeMap::new();
        init.insert(
            role,
            TensorPacket::single(TensorPacket::PORT_INPUT, hx.as_dense().clone()),
        );
        let outs =
            ModelExecutor::forward_dag_ports_for_adapter(&h.inner.instance, &ctx, &init, None)
                .map_err(map_model_err)?;
        let pkt = outs
            .get(&NetRole::LM_HEAD)
            .or_else(|| outs.values().last())
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "forward_dag produced no output packets".to_string(),
                )
            })?;
        let t = pkt
            .get(TensorPacket::PORT_OUTPUT)
            .or_else(|| pkt.iter().next().map(|(_, v)| v))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "output packet has no tensors".to_string(),
                )
            })?;
        *out_slot = SynopTensorHandle::into_raw(t.clone());
        Ok(())
    })
}

/// Creates a `PrecisionMapManager` over the built architecture using `preset_cstr` (NULL defaults to `"mixed_bf16"`).
#[no_mangle]
pub extern "C" fn synop_model_built_arch_precision_manager(
    handle: *const SynopModelBuiltArchHandle,
    preset_cstr: *const c_char,
    out_mgr: *mut *mut SynopModelPrecisionManagerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let preset_name = optional_cstr(preset_cstr, "preset_cstr")?.unwrap_or("mixed_bf16");
        let out_slot = require_non_null_mut(out_mgr, "out_mgr")?;
        let p = parse_quant_preset(preset_name)?;
        let reg = Arc::clone(h.inner.instance.registry());
        let mut defaults = BTreeMap::new();
        for sub in reg.subnets() {
            let entry = p
                .into_entry(sub.role, None, None, None)
                .map_err(map_model_err)?;
            defaults.insert(sub.role, entry);
        }
        let mgr = PrecisionMapManager::new(reg, defaults, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelPrecisionManagerHandle { inner: mgr }));
        Ok(())
    })
}

/// Allocates and binds a zero-initialized `WeightBank` covering all parameters of the built architecture.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_weight_bank(
    handle: *const SynopModelBuiltArchHandle,
    out_bank: *mut *mut SynopModelWeightBankHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_bank, "out_bank")?;
        let ctx = cpu_ctx()?;
        let reg: Arc<NetRegistry> = Arc::clone(h.inner.instance.registry());
        let mut pairs = Vec::new();
        for p in reg.path_registry().params() {
            let t = DenseTensor::zeros_f32(&ctx, &p.shape).map_err(map_compute_err)?;
            pairs.push((p.id, t));
        }
        let binder = WeightBufferBinder::new(reg);
        let bank = binder
            .bind_batch_tensors(&pairs, Vec::new(), 1)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelWeightBankHandle {
            inner: Arc::new(bank),
        }));
        Ok(())
    })
}

/// Creates a lock-free snapshot `AdapterBank` bound to the built architecture and its `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_adapter_bank(
    handle: *const SynopModelBuiltArchHandle,
    weight_bank: *const SynopModelWeightBankHandle,
    max_resident: u32,
    out_bank: *mut *mut SynopModelAdapterBankHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let wb = require_non_null(weight_bank, "weight_bank")?;
        let out_slot = require_non_null_mut(out_bank, "out_bank")?;
        let reg = Arc::clone(h.inner.instance.registry());
        let cap = if max_resident == 0 {
            64usize
        } else {
            max_resident as usize
        };
        let inner =
            AdapterBank::new(reg, Arc::clone(&wb.inner), None, cap).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterBankHandle {
            inner: Arc::new(inner),
        }));
        Ok(())
    })
}

/// Binds a `BuiltArchitecture` and `AdapterBank` into a `BoundModelRuntime`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_bound_runtime(
    handle: *const SynopModelBuiltArchHandle,
    adapter_bank: *const SynopModelAdapterBankHandle,
    out_rt: *mut *mut SynopModelBoundRuntimeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ab = require_non_null(adapter_bank, "adapter_bank")?;
        let out_slot = require_non_null_mut(out_rt, "out_rt")?;
        let inst = Arc::new(h.inner.instance.clone());
        let rt = BoundModelRuntime::new(inst, Arc::clone(&ab.inner)).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBoundRuntimeHandle {
            inner: Arc::new(rt),
        }));
        Ok(())
    })
}

/// Creates an empty CoW `ModelStateContainer` (`StateBank`) scoped to the built architecture's registry.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_state_container(
    handle: *const SynopModelBuiltArchHandle,
    out_state: *mut *mut SynopModelStateContainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_state, "out_state")?;
        let reg = Arc::clone(h.inner.instance.registry());
        let inner = ModelStateContainer::from_entries(reg, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelStateContainerHandle { inner }));
        Ok(())
    })
}

/// Inspects raw Safetensors or GGUF weight source bytes against the built architecture's registry.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_inspect_weight_source(
    handle: *const SynopModelBuiltArchHandle,
    format_cstr: *const c_char,
    raw_bytes: *const u8,
    raw_len: usize,
    out_info: *mut SynopModelWeightSourceInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let format = require_cstr(format_cstr, "format_cstr")?;
        let raw = require_slice(raw_bytes, raw_len, "raw_bytes")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let reg = h.inner.instance.registry();
        match format.to_ascii_lowercase().as_str() {
            "safetensors" => {
                let src = SafetensorsWeightSource::from_bytes(reg, "mem.safetensors", raw, &ctx)
                    .map_err(map_model_err)?;
                *out = SynopModelWeightSourceInfo {
                    total_bytes: src.manifest().total_bytes(),
                    entry_count: src.manifest().entries().len() as u32,
                    _pad0: 0,
                    format_family: copy_str_buf::<48>(src.manifest().format_family()),
                };
                Ok(())
            }
            "gguf" => {
                let src = GgufWeightSource::from_bytes(reg, "mem.gguf", raw)
                    .map_err(map_model_err)?;
                *out = SynopModelWeightSourceInfo {
                    total_bytes: src.manifest().total_bytes(),
                    entry_count: src.manifest().entries().len() as u32,
                    _pad0: 0,
                    format_family: copy_str_buf::<48>(src.manifest().format_family()),
                };
                Ok(())
            }
            other => Err((
                SYNOP_ERR_INVALID_ARG,
                format!("unknown weight source format '{other}' (expected safetensors/gguf)"),
            )),
        }
    })
}
