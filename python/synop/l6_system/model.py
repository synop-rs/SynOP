"""SynOP Layer 4 (`synop-model`): 31-Recipe Architectures, Live Executor, Precision, State, Adapters & Tokenizers."""

from synop._core import model as _model

HfConfig = _model.HfConfig
BuiltArchitecture = _model.BuiltArchitecture
ArchitectureRegistry = _model.ArchitectureRegistry
ModelGraphBuilder = _model.ModelGraphBuilder
KvCachePrecisionSpec = _model.KvCachePrecisionSpec
ModalitySpanHeader = _model.ModalitySpanHeader
EncoderProjectorBridge = _model.EncoderProjectorBridge
Tokenizer = _model.Tokenizer
ByteLevelBpeTokenizer = _model.ByteLevelBpeTokenizer
WordPieceTokenizer = _model.WordPieceTokenizer
UnigramTokenizer = _model.UnigramTokenizer
TokenizerRegistry = _model.TokenizerRegistry
WeightKeyMapper = _model.WeightKeyMapper
ShardedWeightManifest = _model.ShardedWeightManifest
QatStePolicy = _model.QatStePolicy
WeightBank = _model.WeightBank
AdapterBank = _model.AdapterBank
BoundModelRuntime = _model.BoundModelRuntime
ModalityPayload = _model.ModalityPayload
ModalityCodecRegistry = _model.ModalityCodecRegistry
gpt2_byte_to_unicode = _model.gpt2_byte_to_unicode
inspect_weight_source_bytes = _model.inspect_weight_source_bytes
inspect_architecture_topology = _model.inspect_architecture_topology
parse_json_kind = _model.parse_json_kind
list_builtin_recipe_specs = _model.list_builtin_recipe_specs
ActionSafetyBounds = _model.ActionSafetyBounds
PrecisionMapManager = _model.PrecisionMapManager
ModelStateContainer = _model.ModelStateContainer
AdapterLayerWeights = _model.AdapterLayerWeights
PathGlobMatcher = _model.PathGlobMatcher
ParamTransform = _model.ParamTransform
modality_requires_fp32_coords = _model.modality_requires_fp32_coords
modality_hash = _model.modality_hash
blake2b_256 = _model.blake2b_256
precision_scope_from_dtype = _model.precision_scope_from_dtype
all_quant_recipe_presets = _model.all_quant_recipe_presets

__all__ = [
    "HfConfig",
    "BuiltArchitecture",
    "ArchitectureRegistry",
    "ModelGraphBuilder",
    "KvCachePrecisionSpec",
    "ModalitySpanHeader",
    "EncoderProjectorBridge",
    "Tokenizer",
    "ByteLevelBpeTokenizer",
    "WordPieceTokenizer",
    "UnigramTokenizer",
    "TokenizerRegistry",
    "WeightKeyMapper",
    "ShardedWeightManifest",
    "QatStePolicy",
    "WeightBank",
    "AdapterBank",
    "BoundModelRuntime",
    "ModalityPayload",
    "ModalityCodecRegistry",
    "gpt2_byte_to_unicode",
    "inspect_weight_source_bytes",
    "inspect_architecture_topology",
    "parse_json_kind",
    "list_builtin_recipe_specs",
    "ActionSafetyBounds",
    "PrecisionMapManager",
    "ModelStateContainer",
    "AdapterLayerWeights",
    "PathGlobMatcher",
    "ParamTransform",
    "modality_requires_fp32_coords",
    "modality_hash",
    "blake2b_256",
    "precision_scope_from_dtype",
    "all_quant_recipe_presets",
]
