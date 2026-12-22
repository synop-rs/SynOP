use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;

use synop_model::{
    ModelArchFamily, ModelCard, ModelConfig, ModelGraphBuilder, ModelInstance, ModelResult,
    ModelRoleCapabilities, NetRegistry, ParamDescriptor, ParamTransform, PathGlobMatcher,
    PathRegistry, PortEdgeBinding, ShardedWeightManifest, SubnetDescriptor, TopologyEdge,
    WeightKeyMapper, WeightKeyRule,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    SynopModelGraphBuilderHandle, SynopModelParamTransformHandle, SynopModelPathGlobMatcherHandle,
    SynopModelShardedManifestHandle, SynopModelTopologyInfo, SynopModelWeightKeyMapperHandle,
    copy_str_buf, map_model_err, optional_cstr, parse_net_role, require_cstr, write_cstr_buf,
};

// ============================================================================
// 7. PathGlobMatcher, ParamTransform, WeightKeyMapper, ShardedWeightManifest & ModelGraphBuilder
// ============================================================================

/// Compiles a `PathGlobMatcher` pattern.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_new(
    pattern_cstr: *const c_char,
    out_handle: *mut *mut SynopModelPathGlobMatcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let pattern = require_cstr(pattern_cstr, "pattern_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = PathGlobMatcher::compile(pattern).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelPathGlobMatcherHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelPathGlobMatcherHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_free(handle: *mut SynopModelPathGlobMatcherHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_path_glob_matcher_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the compiled glob pattern into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_pattern(
    handle: *const SynopModelPathGlobMatcherHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.pattern(), out_buf, cap, out_len)
    })
}

/// Tests whether `path_cstr` matches the compiled glob pattern.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_matches(
    handle: *const SynopModelPathGlobMatcherHandle,
    path_cstr: *const c_char,
    out_matches: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out = require_non_null_mut(out_matches, "out_matches")?;
        *out = h.inner.matches(path);
        Ok(())
    })
}

/// Constructs a `ParamTransform::WeightNorm`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_weight_norm(
    magnitude_g: *const SynopTensorHandle,
    dim: i8,
    eps: f32,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let mg = require_non_null(magnitude_g, "magnitude_g")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, "weight_norm eps must be finite".to_string()));
        }
        let inner = ParamTransform::WeightNorm {
            dim,
            eps,
            magnitude_g: mg.as_dense().clone(),
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::SpectralNorm`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_spectral_norm(
    u_vec: *const SynopTensorHandle,
    power_iterations: u8,
    eps: f32,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let uv = require_non_null(u_vec, "u_vec")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "spectral_norm eps must be finite".to_string(),
            ));
        }
        let inner = ParamTransform::SpectralNorm {
            power_iterations: if power_iterations == 0 {
                1
            } else {
                power_iterations
            },
            eps,
            u_vec: uv.as_dense().clone(),
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::SemiStructured2To4`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_semi_structured_2to4(
    mask_2_4: *const SynopTensorHandle,
    inner_axis: u8,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let m = require_non_null(mask_2_4, "mask_2_4")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ParamTransform::SemiStructured2To4 {
            mask_2_4: m.as_dense().clone(),
            inner_axis,
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::ScaleShift` (`shift` may be NULL).
#[no_mangle]
pub extern "C" fn synop_model_param_transform_scale_shift(
    scale: *const SynopTensorHandle,
    shift: *const SynopTensorHandle,
    axis: i8,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let sc = require_non_null(scale, "scale")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sh = if shift.is_null() {
            None
        } else {
            Some(require_non_null(shift, "shift")?.as_dense().clone())
        };
        let inner = ParamTransform::ScaleShift {
            scale: sc.as_dense().clone(),
            shift: sh,
            axis,
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelParamTransformHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_param_transform_free(handle: *mut SynopModelParamTransformHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_param_transform_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Applies `ParamTransform` to `weight` and returns the transformed tensor.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_apply(
    handle: *const SynopModelParamTransformHandle,
    weight: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hw = require_non_null(weight, "weight")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.apply(&ctx, hw.as_dense()).map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Creates an empty `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_new(
    out_handle: *mut *mut SynopModelWeightKeyMapperHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelWeightKeyMapperHandle {
            inner: WeightKeyMapper::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelWeightKeyMapperHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_free(
    handle: *mut SynopModelWeightKeyMapperHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_weight_key_mapper_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Adds an exact key mapping rule (`hf_key -> synop_key`).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_add_exact(
    handle: *mut SynopModelWeightKeyMapperHandle,
    hf_key_cstr: *const c_char,
    synop_key_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hf = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let sy = require_cstr(synop_key_cstr, "synop_key_cstr")?;
        h.inner.add_exact(hf.to_string(), sy.to_string());
        Ok(())
    })
}

/// Adds a prefix key mapping rule (`hf_prefix -> synop_prefix`).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_add_prefix(
    handle: *mut SynopModelWeightKeyMapperHandle,
    hf_prefix_cstr: *const c_char,
    synop_prefix_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hf = require_cstr(hf_prefix_cstr, "hf_prefix_cstr")?;
        let sy = require_cstr(synop_prefix_cstr, "synop_prefix_cstr")?;
        h.inner.add_prefix(hf.to_string(), sy.to_string());
        Ok(())
    })
}

/// Queries the number of registered `WeightKeyRule` entries in a `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_rule_count(
    handle: *const SynopModelWeightKeyMapperHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let rules: &[WeightKeyRule] = h.inner.rules();
        *out = rules.len() as u32;
        Ok(())
    })
}

/// Maps a HuggingFace key to a SynOP key (`*out_found = false` if no rule matches).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_map_hf_to_synop(
    handle: *const SynopModelWeightKeyMapperHandle,
    hf_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.map_hf_to_synop(key) {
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

/// Maps a SynOP key back to a HuggingFace key (`*out_found = false` if no rule matches).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_map_synop_to_hf(
    handle: *const SynopModelWeightKeyMapperHandle,
    synop_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(synop_key_cstr, "synop_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.map_synop_to_hf(key) {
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

/// Constructs a ZIP-Slip guarded `ShardedWeightManifest` (`shard_digests_32` has `shard_count * 32` bytes).
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_new(
    format_family_cstr: *const c_char,
    shard_paths: *const *const c_char,
    shard_byte_sizes: *const u64,
    shard_digests_32: *const u8,
    shard_count: usize,
    out_handle: *mut *mut SynopModelShardedManifestHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let fmt = require_cstr(format_family_cstr, "format_family_cstr")?;
        let path_ptrs = require_slice(shard_paths, shard_count, "shard_paths")?;
        let sizes = require_slice(shard_byte_sizes, shard_count, "shard_byte_sizes")?;
        let digest_bytes_len = shard_count
            .checked_mul(32)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "shard_count overflow".to_string()))?;
        let digest_bytes =
            require_slice(shard_digests_32, digest_bytes_len, "shard_digests_32")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut owned_paths = Vec::with_capacity(shard_count);
        for (i, &pp) in path_ptrs.iter().enumerate() {
            owned_paths.push(require_cstr(pp, &format!("shard_paths[{i}]"))?);
        }
        let mut digests = Vec::with_capacity(shard_count);
        for chunk in digest_bytes.chunks_exact(32) {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(chunk);
            digests.push(arr);
        }
        let inner = ShardedWeightManifest::new(
            fmt.to_string(),
            &owned_paths,
            sizes.to_vec(),
            digests,
            Vec::new(),
        )
        .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelShardedManifestHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelShardedManifestHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_free(handle: *mut SynopModelShardedManifestHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_sharded_manifest_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the shard count of a `ShardedWeightManifest`.
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_shard_count(
    handle: *const SynopModelShardedManifestHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.shard_rel_paths().len() as u32;
        Ok(())
    })
}

/// Queries the deterministic 64-bit fingerprint of a `ShardedWeightManifest`.
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_fingerprint(
    handle: *const SynopModelShardedManifestHandle,
    out_fingerprint: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_fingerprint, "out_fingerprint")?;
        *out = h.inner.manifest_fingerprint();
        Ok(())
    })
}

/// Creates a custom multi-subnet `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_new(
    model_id_cstr: *const c_char,
    hidden_size: u32,
    out_handle: *mut *mut SynopModelGraphBuilderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let model_id = optional_cstr(model_id_cstr, "model_id_cstr")?.unwrap_or("custom_dag");
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let hs = if hidden_size == 0 { 16 } else { hidden_size };
        let cfg = ModelConfig::simple_decoder(32, hs, 1, 2);
        let card = ModelCard::new(
            model_id.to_string(),
            "v1",
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities(0),
        );
        let b = ModelGraphBuilder::new(cfg, dev)
            .map_err(map_model_err)?
            .with_card(card);
        *out_slot = Box::into_raw(Box::new(SynopModelGraphBuilderHandle { inner: Some(b) }));
        Ok(())
    })
}

/// Frees a `SynopModelGraphBuilderHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_free(handle: *mut SynopModelGraphBuilderHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_graph_builder_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Appends a `Linear` unary subnet to `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_add_linear_subnet(
    handle: *mut SynopModelGraphBuilderHandle,
    role_cstr: *const c_char,
    in_features: u32,
    out_features: u32,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let ctx = cpu_ctx()?;
        let mut rng = synop_nn::SplitMix64::new(seed);
        let lin = Arc::new(
            synop_nn::Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(map_compute_err)?,
        );
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        match b.add_unary_subnet(role, lin) {
            Ok(next) => {
                h.inner = Some(next);
                Ok(())
            }
            Err(e) => Err(map_model_err(e)),
        }
    })
}

/// Connects two named ports between subnets in `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_connect_ports(
    handle: *mut SynopModelGraphBuilderHandle,
    src_role_cstr: *const c_char,
    src_port_cstr: *const c_char,
    dst_role_cstr: *const c_char,
    dst_port_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let src_role = parse_net_role(require_cstr(src_role_cstr, "src_role_cstr")?)?;
        let src_port = require_cstr(src_port_cstr, "src_port_cstr")?;
        let dst_role = parse_net_role(require_cstr(dst_role_cstr, "dst_role_cstr")?)?;
        let dst_port = require_cstr(dst_port_cstr, "dst_port_cstr")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        let next = b
            .connect_ports(
                src_role,
                src_port.to_string(),
                dst_role,
                dst_port.to_string(),
            )
            .map_err(map_model_err)?;
        h.inner = Some(next);
        Ok(())
    })
}

/// Pins a canonical parameter path to GATE-07 FP32 coordinates in `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_pin_fp32_coord_path(
    handle: *mut SynopModelGraphBuilderHandle,
    canonical_path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let path = require_cstr(canonical_path_cstr, "canonical_path_cstr")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        h.inner = Some(b.pin_fp32_coord_path(path.to_string()));
        Ok(())
    })
}

/// Finalizes `ModelGraphBuilder` into a frozen `ModelInstance` and writes its topology summary.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_build_summary(
    handle: *mut SynopModelGraphBuilderHandle,
    out_topology: *mut SynopModelTopologyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_topology, "out_topology")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        let inst: ModelResult<ModelInstance> = b.build();
        let inst = inst.map_err(map_model_err)?;
        let reg: &NetRegistry = inst.registry();
        let path_reg: &PathRegistry = reg.path_registry();
        let subnets: &[SubnetDescriptor] = reg.subnets();
        let params: &[ParamDescriptor] = path_reg.params();
        let edges: &[TopologyEdge] = reg.edges();
        let bindings: &[PortEdgeBinding] = reg.port_bindings();
        let caps: ModelRoleCapabilities = inst.card().capabilities;
        *out = SynopModelTopologyInfo {
            role_capabilities_bits: u64::from(caps.0),
            subnet_count: subnets.len() as u32,
            param_count: params.len() as u32,
            edge_count: edges.len() as u32,
            port_binding_count: bindings.len() as u32,
            model_id: copy_str_buf::<96>(&inst.card().model_id),
        };
        Ok(())
    })
}
