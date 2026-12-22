use core::ffi::c_char;

use synop_model::{
    ArchitectureRegistry,
    JsonValue, ModalityHash, ModalitySpanHeader,
    ModelConfig,
    PathPrecisionEntry, StateEpochStamp, WeightShardEntry, WeightSourceRegistry,
    gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null_mut,
};

use super::types::{
    QUANT_RECIPE_PRESET_NAMES, SynopModelArchitectureCatalog, builtin_recipes, map_model_err,
    require_cstr, write_cstr_buf,
};

// ============================================================================
// 8. JSON Parser, Builtin Recipe Specs & Full 138-Symbol Architecture Catalog
// ============================================================================

/// Parses a JSON string using SynOP's zero-crate RFC 8259 parser and writes its value kind
/// (`"null"`, `"bool"`, `"number"`, `"string"`, `"array"`, `"object"`) into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_parse_json_kind(
    json_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let v = JsonValue::parse(json).map_err(map_model_err)?;
        let kind = match v {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "bool",
            JsonValue::Number(_) => "number",
            JsonValue::String(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        };
        write_cstr_buf(kind, out_buf, cap, out_len)
    })
}

/// Queries the number of built-in `ModelArchitectureRecipe` families (31).
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_count(out_count: *mut usize) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = builtin_recipes().len();
        Ok(())
    })
}

/// Writes the `family_name()` of built-in recipe `index` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_family_at(
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let recipes = builtin_recipes();
        let r = recipes.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        write_cstr_buf(r.family_name(), out_buf, cap, out_len)
    })
}

/// Queries how many HuggingFace `model_type` strings built-in recipe `recipe_index` supports.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_model_type_count(
    recipe_index: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        let recipes = builtin_recipes();
        let r = recipes.get(recipe_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {recipe_index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        *out = r.supported_model_types().len();
        Ok(())
    })
}

/// Writes the `type_index`-th supported `model_type` string of built-in recipe `recipe_index`.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_model_type_at(
    recipe_index: usize,
    type_index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let recipes = builtin_recipes();
        let r = recipes.get(recipe_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {recipe_index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        let types = r.supported_model_types();
        let mt = types.get(type_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "model_type index {type_index} out of range for recipe '{0}' (len={1})",
                    r.family_name(),
                    types.len()
                ),
            )
        })?;
        write_cstr_buf(mt, out_buf, cap, out_len)
    })
}

/// Populates `SynopModelArchitectureCatalog` with live Layer 4 metadata and a compile-time
/// type/function witness.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_model_architecture_catalog(
    out_catalog: *mut SynopModelArchitectureCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_catalog, "out_catalog")?;

        let reg = ArchitectureRegistry::with_builtin_recipes();
        let ws_reg = WeightSourceRegistry::with_builtins();
        let (b2u, _) = rust_gpt2_byte_to_unicode();

        *out = SynopModelArchitectureCatalog {
            exported_symbol_count: 138,
            builtin_recipe_count: reg.recipe_count() as u32,
            quant_recipe_preset_count: QUANT_RECIPE_PRESET_NAMES.len() as u32,
            weight_source_format_count: ws_reg.registered_formats().len() as u32,
            gpt2_unicode_vocab_size: b2u.len() as u32,
            model_config_bytes: core::mem::size_of::<ModelConfig>() as u32,
            path_precision_entry_bytes: core::mem::size_of::<PathPrecisionEntry>() as u32,
            state_epoch_stamp_bytes: core::mem::size_of::<StateEpochStamp>() as u32,
            modality_hash_bytes: core::mem::size_of::<ModalityHash>() as u32,
            modality_span_header_bytes: core::mem::size_of::<ModalitySpanHeader>() as u32,
            weight_shard_entry_bytes: core::mem::size_of::<WeightShardEntry>() as u32,
            _pad0: 0,
        };
        Ok(())
    })
}
