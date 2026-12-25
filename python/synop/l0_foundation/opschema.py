"""`synop.opschema` — Foundation Layer 63-op schema enums + live `.rodata` descriptor lookup."""

from __future__ import annotations

from synop._core import opschema as _live
from synop.l0_foundation._opschema_generated import (
    CORE_OP_COUNT,
    OP_META_REGISTRY,
    SCHEMA_ABI_VERSION,
    DeviceCapabilitiesSummary,
    DeviceHandle,
    DeviceKind,
    ExecutionContext,
    FiveAxisNumericPolicy,
    OpCode,
    OpFlags,
    TensorShapeSpec,
)

OpDescriptor = _live.OpDescriptor
CompileContext = _live.CompileContext
TOTAL_DEFINED_CORE_OPS = _live.TOTAL_DEFINED_CORE_OPS
list_ops = _live.list_ops
get_op = _live.get_op
get_op_by_name = _live.get_op_by_name
get_op_numeric_policy = _live.get_op_numeric_policy
infer_core_op_meta = _live.infer_core_op_meta
get_op_details = _live.get_op_details
opschema_slot_catalog = _live.opschema_slot_catalog

__all__ = [
    "SCHEMA_ABI_VERSION",
    "CORE_OP_COUNT",
    "OP_META_REGISTRY",
    "DeviceKind",
    "OpFlags",
    "OpCode",
    "DeviceHandle",
    "TensorShapeSpec",
    "FiveAxisNumericPolicy",
    "ExecutionContext",
    "DeviceCapabilitiesSummary",
    "OpDescriptor",
    "CompileContext",
    "TOTAL_DEFINED_CORE_OPS",
    "list_ops",
    "get_op",
    "get_op_by_name",
    "get_op_numeric_policy",
    "infer_core_op_meta",
    "get_op_details",
    "opschema_slot_catalog",
]
