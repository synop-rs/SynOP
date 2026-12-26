"""SynOP Layer 3 (`synop-nn`): Neural Layers, Frontier Sequence/MoE/DLM/Speculative/GNN/SNN/World Blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence as _Sequence

from synop._core import nn as _nn

if TYPE_CHECKING:
    from synop._core import Tensor
from synop._nn_module import (
    GELU,
    Linear,
    Module,
    MultiheadAttention,
    Parameter,
    ReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Tanh,
    TransformerEncoderLayer,
    functional,
)

# Core & spatial layers
Embedding = _nn.Embedding
RmsNorm = _nn.RmsNorm
LayerNorm = _nn.LayerNorm
GroupNorm = _nn.GroupNorm
BatchNorm1d = _nn.BatchNorm1d
BatchNorm2d = _nn.BatchNorm2d
InstanceNorm2d = _nn.InstanceNorm2d
Conv1d = _nn.Conv1d
Conv2d = _nn.Conv2d
Conv3d = _nn.Conv3d
ConvTranspose2d = _nn.ConvTranspose2d
MaxPool2d = _nn.MaxPool2d
AvgPool2d = _nn.AvgPool2d
AdaptiveAvgPool2d = _nn.AdaptiveAvgPool2d
Upsample2d = _nn.Upsample2d
PixelShuffle = _nn.PixelShuffle
PixelUnshuffle = _nn.PixelUnshuffle
Pad2d = _nn.Pad2d
Dropout = _nn.Dropout
Dropout2d = _nn.Dropout2d
DropPath = _nn.DropPath
PReLU = _nn.PReLU
Flatten = _nn.Flatten

# Residual highways & Birkhoff polytope
build_helmert_basis = _nn.build_helmert_basis
RaonHelmertRadialProjector = _nn.RaonHelmertRadialProjector
SinkhornKnoppProjector = _nn.SinkhornKnoppProjector
ManifoldHyperConnection = _nn.ManifoldHyperConnection

# Frontier sequence, attention, MoE, LLM, SSM, Engram, HNet, Scientific
MultiHeadAttention = _nn.MultiHeadAttention
UniversalAttention = _nn.UniversalAttention
SparseAttentionBlock = _nn.SparseAttentionBlock
LinearAttention = _nn.LinearAttention
UniversalMoeBlock = _nn.UniversalMoeBlock
LlamaConfig = _nn.LlamaConfig
KvCache = _nn.KvCache
LlamaForCausalLM = _nn.LlamaForCausalLM
SsmBlock = _nn.SsmBlock
EngramMemoryBlock = _nn.EngramMemoryBlock
HNetBlock = _nn.HNetBlock
Fno2dBlock = _nn.Fno2dBlock
TttLinearBlock = _nn.TttLinearBlock

# Diffusion / Flow / Discrete Diffusion
NoiseFlowScheduler = _nn.NoiseFlowScheduler
ConditionedDiTBlock = _nn.ConditionedDiTBlock
DiscreteDiffusionScheduler = _nn.DiscreteDiffusionScheduler

# Speculative drafters
MtpModuleChain = _nn.MtpModuleChain
DFlashBlockDiffusionDrafter = _nn.DFlashBlockDiffusionDrafter
DSparkConfidenceDrafter = _nn.DSparkConfidenceDrafter


def dloop_stage_confidence(
    probs: _Sequence[float],
    metric: str = "sum_log_prob",
) -> float:
    """Computes NAVER DLoop stage confidence score over drafted token probabilities.

    Supports `metric` in `('sum_log_prob', 'mean_log_prob', 'product_prob')`.
    """
    return float(_nn.dloop_stage_confidence([float(p) for p in probs], metric=metric))


def rtc_blend_prefix_inpaint(
    prev_chunk: _Sequence[float],
    proposed_chunk: _Sequence[float],
    horizon: int,
    action_dim: int,
    committed_prefix_len: int,
    delay_steps: int,
    soft_mask_decay: float = 2.0,
) -> list[float]:
    """Real-Time Chunking (RTC) prefix-preserving action chunk stitching with exponential soft-mask blending."""
    return list(
        _nn.rtc_blend_prefix_inpaint(
            [float(v) for v in prev_chunk],
            [float(v) for v in proposed_chunk],
            int(horizon),
            int(action_dim),
            int(committed_prefix_len),
            int(delay_steps),
            soft_mask_decay=float(soft_mask_decay),
        )
    )


def latent_cycle_shift_frames(
    video_latent: Tensor,
    shift_offset: int,
    inverse: bool = False,
) -> Tensor:
    """Circularly shifts (or unshifts when `inverse=True`) a 4D `[B, F, S, D]` video latent along frame axis `F`."""
    return _nn.latent_cycle_shift_frames(
        video_latent,
        int(shift_offset),
        inverse=bool(inverse),
    )

# GNN
GraphBatch = _nn.GraphBatch
GcnConv = _nn.GcnConv
GatV2Conv = _nn.GatV2Conv
GraphSageConv = _nn.GraphSageConv
GinConv = _nn.GinConv
GraphTransformerGpsBlock = _nn.GraphTransformerGpsBlock

# Neuromorphic SNN
LifNeuron = _nn.LifNeuron
PlifNeuron = _nn.PlifNeuron
AlifNeuron = _nn.AlifNeuron
AelifNeuron = _nn.AelifNeuron
IzhikevichNeuron = _nn.IzhikevichNeuron
SpikformerBlock = _nn.SpikformerBlock
BitPackedSpikeLinear = _nn.BitPackedSpikeLinear
EpropLinear = _nn.EpropLinear
StdpSynapse = _nn.StdpSynapse

# Embodied / World
ActionConditionedDynamics = _nn.ActionConditionedDynamics
ContinuousActionHead = _nn.ContinuousActionHead
DeformConv2d = _nn.DeformConv2d
SpectralConv1d = _nn.SpectralConv1d
SpectralConv2d = _nn.SpectralConv2d
EquivariantTpLayer = _nn.EquivariantTpLayer
AelifSpikingBlock = _nn.AelifSpikingBlock
MpnnEdgeConv = _nn.MpnnEdgeConv
RGcnConv = _nn.RGcnConv
GlobalGraphPool = _nn.GlobalGraphPool
MultiHeadNgramHasher = _nn.MultiHeadNgramHasher
DynamicChunkRouter = _nn.DynamicChunkRouter
HardwareAwareConfidenceScheduler = _nn.HardwareAwareConfidenceScheduler
HyperConnection = _nn.HyperConnection
GatedResidualConnection = _nn.GatedResidualConnection
AttentionResidualConnection = _nn.AttentionResidualConnection
join_param_path = _nn.join_param_path
GruCell = _nn.GruCell
LstmCell = _nn.LstmCell
LoopedTransformerBlock = _nn.LoopedTransformerBlock
QuantizedLinearQ4_0 = _nn.QuantizedLinearQ4_0
SwiGluExpert = _nn.SwiGluExpert
LatentBottleneckProjector = _nn.LatentBottleneckProjector
AuxLossFreeBiasState = _nn.AuxLossFreeBiasState
AvgPoolCompressor = _nn.AvgPoolCompressor
SoftmaxPoolCompressor = _nn.SoftmaxPoolCompressor
FpsL2KMeansCompressor = _nn.FpsL2KMeansCompressor
StandardResidual = _nn.StandardResidual
TensorDataset = _nn.TensorDataset
DataLoader = _nn.DataLoader
VoxelRulebook = _nn.VoxelRulebook
SubmanifoldSparseConv3d = _nn.SubmanifoldSparseConv3d
MoeLayer = _nn.MoeLayer
SharedExpertBranch = _nn.SharedExpertBranch
HeavyKvCompressor = _nn.HeavyKvCompressor
RunningNormStats = _nn.RunningNormStats
PORT_AUX_KL_LOSS = _nn.PORT_AUX_KL_LOSS
PORT_LOOKAHEAD_HIDDEN = _nn.PORT_LOOKAHEAD_HIDDEN
PORT_PRECOMPUTED_TOPK = _nn.PORT_PRECOMPUTED_TOPK
PORT_SELECTED_TOPK = _nn.PORT_SELECTED_TOPK
nn_enum_catalog = _nn.nn_enum_catalog
LlamaBlock = _nn.LlamaBlock
QuantizedLlamaForCausalLM = _nn.QuantizedLlamaForCausalLM
HNetRaggedBackbone = _nn.HNetRaggedBackbone
MtpDepthHead = _nn.MtpDepthHead
UniversalMoeRouter = _nn.UniversalMoeRouter
HybridSequenceBlock = _nn.HybridSequenceBlock
ResidualBlock = _nn.ResidualBlock
UnaryPortAdapter = _nn.UnaryPortAdapter
PortCrossFusionBlock = _nn.PortCrossFusionBlock
LutTokenCanonicalizer = _nn.LutTokenCanonicalizer
NoiseInjectionConfig = _nn.NoiseInjectionConfig
FlowChurnConfig = _nn.FlowChurnConfig
DiffusionStepOptions = _nn.DiffusionStepOptions

# Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
SwinWindowAttention = _nn.SwinWindowAttention
AxialAttention = _nn.AxialAttention
MMDiTBlock = _nn.MMDiTBlock
AudioVisualSyncBlock = _nn.AudioVisualSyncBlock
CausalConv3d = _nn.CausalConv3d
ConvTranspose1d = _nn.ConvTranspose1d
SnakeActivation = _nn.SnakeActivation
TriangleAttention = _nn.TriangleAttention
TriangleMultiplicativeUpdate = _nn.TriangleMultiplicativeUpdate
InvariantPointAttention = _nn.InvariantPointAttention
MultiScaleDeformableAttention = _nn.MultiScaleDeformableAttention
ConvTranspose3d = _nn.ConvTranspose3d
PatchEmbed3d = _nn.PatchEmbed3d
Unpatchify3d = _nn.Unpatchify3d
SinusoidalTimestepEmbed = _nn.SinusoidalTimestepEmbed
cfg_combine = _nn.cfg_combine
fape_loss = _nn.fape_loss

__all__ = [
    "Parameter", "Module", "Sequential", "ReLU", "GELU", "SiLU", "Sigmoid", "Tanh",
    "MultiheadAttention", "TransformerEncoderLayer", "functional",
    "Linear", "Embedding", "RmsNorm", "LayerNorm", "GroupNorm", "BatchNorm1d",
    "BatchNorm2d", "InstanceNorm2d", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d",
    "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "Upsample2d", "PixelShuffle",
    "PixelUnshuffle", "Pad2d", "Dropout", "Dropout2d", "DropPath", "PReLU", "Flatten",
    "build_helmert_basis", "RaonHelmertRadialProjector", "SinkhornKnoppProjector",
    "ManifoldHyperConnection",
    "MultiHeadAttention", "UniversalAttention", "SparseAttentionBlock", "LinearAttention",
    "UniversalMoeBlock", "LlamaConfig", "KvCache", "LlamaForCausalLM", "SsmBlock",
    "EngramMemoryBlock", "HNetBlock", "Fno2dBlock", "TttLinearBlock",
    "NoiseFlowScheduler", "ConditionedDiTBlock", "DiscreteDiffusionScheduler",
    "MtpModuleChain", "DFlashBlockDiffusionDrafter", "DSparkConfidenceDrafter",
    "dloop_stage_confidence", "rtc_blend_prefix_inpaint", "latent_cycle_shift_frames",
    "GraphBatch", "GcnConv", "GatV2Conv", "GraphSageConv", "GinConv",
    "GraphTransformerGpsBlock",
    "LifNeuron", "PlifNeuron", "AlifNeuron", "AelifNeuron", "IzhikevichNeuron",
    "SpikformerBlock", "BitPackedSpikeLinear", "EpropLinear", "StdpSynapse",
    "ActionConditionedDynamics", "ContinuousActionHead",
    "DeformConv2d", "SpectralConv1d", "SpectralConv2d", "EquivariantTpLayer",
    "AelifSpikingBlock", "MpnnEdgeConv", "RGcnConv", "GlobalGraphPool",
    "MultiHeadNgramHasher", "DynamicChunkRouter", "HardwareAwareConfidenceScheduler",
    "HyperConnection", "GatedResidualConnection", "AttentionResidualConnection",
    "join_param_path", "GruCell", "LstmCell", "LoopedTransformerBlock",
    "QuantizedLinearQ4_0", "SwiGluExpert", "LatentBottleneckProjector",
    "AuxLossFreeBiasState", "AvgPoolCompressor", "SoftmaxPoolCompressor",
    "FpsL2KMeansCompressor", "StandardResidual", "TensorDataset", "DataLoader",
    "VoxelRulebook", "SubmanifoldSparseConv3d", "MoeLayer",
    "SharedExpertBranch", "HeavyKvCompressor", "RunningNormStats",
    "PORT_AUX_KL_LOSS", "PORT_LOOKAHEAD_HIDDEN", "PORT_PRECOMPUTED_TOPK",
    "PORT_SELECTED_TOPK", "nn_enum_catalog", "LlamaBlock", "QuantizedLlamaForCausalLM",
    "HNetRaggedBackbone", "MtpDepthHead", "UniversalMoeRouter", "HybridSequenceBlock",
    "ResidualBlock", "UnaryPortAdapter", "PortCrossFusionBlock", "LutTokenCanonicalizer",
    "NoiseInjectionConfig", "FlowChurnConfig", "DiffusionStepOptions",
    "SwinWindowAttention", "AxialAttention", "MMDiTBlock", "AudioVisualSyncBlock",
    "CausalConv3d", "ConvTranspose1d", "SnakeActivation", "TriangleAttention",
    "TriangleMultiplicativeUpdate", "InvariantPointAttention",
    "MultiScaleDeformableAttention", "ConvTranspose3d", "PatchEmbed3d", "Unpatchify3d",
    "SinusoidalTimestepEmbed", "cfg_combine", "fape_loss",
    # PyTorch full parity: init, losses, containers, layers, activations, RNNs, Transformers, utils
    "init", "utils",
    "CrossEntropyLoss", "NLLLoss", "BCELoss", "BCEWithLogitsLoss", "MSELoss", "L1Loss",
    "SmoothL1Loss", "HuberLoss", "KLDivLoss", "CTCLoss", "CosineEmbeddingLoss",
    "MarginRankingLoss", "TripletMarginLoss", "TripletMarginWithDistanceLoss",
    "PoissonNLLLoss", "GaussianNLLLoss", "HingeEmbeddingLoss", "SoftMarginLoss",
    "MultiMarginLoss", "MultiLabelMarginLoss", "MultiLabelSoftMarginLoss",
    "Identity", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict",
    "Bilinear", "LazyLinear", "EmbeddingBag",
    "BatchNorm3d", "SyncBatchNorm", "InstanceNorm1d", "InstanceNorm3d", "RMSNorm",
    "Dropout1d", "Dropout3d", "AlphaDropout",
    "MaxPool1d", "MaxPool3d", "AvgPool1d", "AvgPool3d",
    "AdaptiveAvgPool1d", "AdaptiveAvgPool3d", "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
    "Unflatten", "Upsample", "ConstantPad2d", "ZeroPad2d", "ReflectionPad2d", "ReplicationPad2d",
    "ReLU6", "LeakyReLU", "ELU", "SELU", "CELU", "Mish", "Hardswish", "Hardsigmoid", "Hardtanh",
    "Softmax", "LogSoftmax", "Softplus", "Softsign", "GLU", "Threshold",
    "RNNCell", "LSTMCell", "GRUCell", "RNN", "LSTM", "GRU",
    "TransformerEncoder", "TransformerDecoderLayer", "TransformerDecoder", "Transformer",
    "CosineSimilarity", "PairwiseDistance",
]

from synop import nn_init as init
from synop.nn_losses import (
    BCELoss,
    BCEWithLogitsLoss,
    CosineEmbeddingLoss,
    CrossEntropyLoss,
    CTCLoss,
    GaussianNLLLoss,
    HingeEmbeddingLoss,
    HuberLoss,
    KLDivLoss,
    L1Loss,
    MarginRankingLoss,
    MSELoss,
    MultiLabelMarginLoss,
    MultiLabelSoftMarginLoss,
    MultiMarginLoss,
    NLLLoss,
    PoissonNLLLoss,
    SmoothL1Loss,
    SoftMarginLoss,
    TripletMarginLoss,
    TripletMarginWithDistanceLoss,
)
from synop.nn_layers import (
    AdaptiveAvgPool1d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool1d,
    AdaptiveMaxPool2d,
    AdaptiveMaxPool3d,
    AlphaDropout,
    AvgPool1d,
    AvgPool3d,
    BatchNorm3d,
    Bilinear,
    CELU,
    ConstantPad2d,
    CosineSimilarity,
    Dropout1d,
    Dropout3d,
    ELU,
    EmbeddingBag,
    GLU,
    GRU,
    GRUCell,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    Identity,
    InstanceNorm1d,
    InstanceNorm3d,
    LSTM,
    LSTMCell,
    LazyLinear,
    LeakyReLU,
    LogSoftmax,
    MaxPool1d,
    MaxPool3d,
    Mish,
    ModuleDict,
    ModuleList,
    PairwiseDistance,
    ParameterDict,
    ParameterList,
    RMSNorm,
    RNN,
    RNNCell,
    ReLU6,
    ReflectionPad2d,
    ReplicationPad2d,
    SELU,
    Softmax,
    Softplus,
    Softsign,
    SyncBatchNorm,
    Threshold,
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    Unflatten,
    Upsample,
    ZeroPad2d,
    utils,
)

import sys as _sys
from types import SimpleNamespace as _SimpleNamespace
from synop import (
    algebra as _algebra,
    analysis as _analysis,
    geometry as _geometry,
    linalg as _linalg,
    special as _special,
)

# Direct NN -> Math library reference (`synop.nn.math`)
math = _SimpleNamespace(
    algebra=_algebra,
    analysis=_analysis,
    geometry=_geometry,
    linalg=_linalg,
    special=_special,
)

__path__ = []  # allow `import synop.nn.functional`, `import synop.nn.init`, `import synop.nn.utils`, `import synop.nn.math`
_sys.modules.setdefault("synop.nn.functional", functional)
_sys.modules.setdefault("synop.nn.init", init)
_sys.modules.setdefault("synop.nn.utils", utils)
_sys.modules.setdefault("synop.nn.math", math)
