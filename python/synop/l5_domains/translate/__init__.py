"""SynOP Central Hub Cross-Framework Transpiler, Weight Translator, and Equivalence Oracle."""

from __future__ import annotations

from synop._core import translate as _core_translate

apply_weight_remap_f32 = _core_translate.apply_weight_remap_f32
build_weight_remap_plan_json = _core_translate.build_weight_remap_plan_json
certify_model_hub_json = _core_translate.certify_model_hub_json
dialect_preamble_info = _core_translate.dialect_preamble_info
execute_canonical_oracle_f32 = _core_translate.execute_canonical_oracle_f32
fuse_qkv_f32 = _core_translate.fuse_qkv_f32
ingest_hf_config_json = _core_translate.ingest_hf_config_json
init_deterministic_params_f32 = _core_translate.init_deterministic_params_f32
list_canonical_rewrite_ops = _core_translate.list_canonical_rewrite_ops
purify_and_verify_json = _core_translate.purify_and_verify_json
resolve_canonical_op = _core_translate.resolve_canonical_op
rope_half_to_interleaved_f32 = _core_translate.rope_half_to_interleaved_f32
rope_interleaved_to_half_f32 = _core_translate.rope_interleaved_to_half_f32
split_fused_qkv_f32 = _core_translate.split_fused_qkv_f32
supported_dialects = _core_translate.supported_dialects
supported_hf_families = _core_translate.supported_hf_families
translate_kwarg_through_hub = _core_translate.translate_kwarg_through_hub
translate_symbol_through_hub = _core_translate.translate_symbol_through_hub
transpile_hf_config_json = _core_translate.transpile_hf_config_json
transpile_ir_json = _core_translate.transpile_ir_json
transpose_2d_f32 = _core_translate.transpose_2d_f32
transpose_hwio_to_oihw_f32 = _core_translate.transpose_hwio_to_oihw_f32
transpose_oihw_to_hwio_f32 = _core_translate.transpose_oihw_to_hwio_f32
verify_numerical_equivalence = _core_translate.verify_numerical_equivalence
weave_all_json = _core_translate.weave_all_json
from synop.l5_domains.translate.ast_ingest import (
    CANONICAL_IR_SCHEMA_VERSION,
    detect_source_dialect,
    ingest_python_source,
    ingest_python_source_json,
)
from synop.l5_domains.translate.source_rewriter import (
    SourceRewriteReceipt,
    has_dynamic_control_flow,
    rewrite_source,
)
from synop.l5_domains.translate.transpiler import (
    AutonomousTranspiler,
    MigrationReceipt,
    transpile_code,
    transpile_hf_config,
    verify_huggingface_live,
    verify_pytorch_equivalence,
    weave_all_targets,
)

__all__ = [
    "CANONICAL_IR_SCHEMA_VERSION",
    "AutonomousTranspiler",
    "MigrationReceipt",
    "SourceRewriteReceipt",
    "apply_weight_remap_f32",
    "build_weight_remap_plan_json",
    "certify_model_hub_json",
    "detect_source_dialect",
    "dialect_preamble_info",
    "execute_canonical_oracle_f32",
    "fuse_qkv_f32",
    "has_dynamic_control_flow",
    "ingest_hf_config_json",
    "ingest_python_source",
    "ingest_python_source_json",
    "init_deterministic_params_f32",
    "list_canonical_rewrite_ops",
    "purify_and_verify_json",
    "resolve_canonical_op",
    "rewrite_source",
    "rope_half_to_interleaved_f32",
    "rope_interleaved_to_half_f32",
    "split_fused_qkv_f32",
    "supported_dialects",
    "supported_hf_families",
    "translate_kwarg_through_hub",
    "translate_symbol_through_hub",
    "transpile_code",
    "transpile_hf_config",
    "transpile_hf_config_json",
    "transpile_ir_json",
    "transpose_2d_f32",
    "transpose_hwio_to_oihw_f32",
    "transpose_oihw_to_hwio_f32",
    "verify_huggingface_live",
    "verify_numerical_equivalence",
    "verify_pytorch_equivalence",
    "weave_all_json",
    "weave_all_targets",
]
