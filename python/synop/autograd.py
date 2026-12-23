"""SynOP Layer 3 (`synop-math`): Reverse/Forward-Mode AD, 12 Optimizers, 9 LR Schedulers & Implicit/ODE."""

from synop._core import autograd as _ag
from synop.engine import (
    AnalysisEngineSession,
    CalculusEngineSession,
    GradEngineSession,
    GradMap,
    GradPolicy,
    LossValue,
    ParamId,
    RustAnalysisEngine as AnalysisEngine,
    RustCalculusEngine as CalculusEngine,
    RustGradEngine as GradEngine,
    analysis_engine,
    calculus_engine,
    get_active_engine,
    grad_engine,
    no_grad,
    quadrature_nodes_weights,
)

Tape = _ag.Tape
TrackedTensor = _ag.TrackedTensor
GradStore = _ag.GradStore
CalculusNodeInfo = _ag.CalculusNodeInfo
from synop.analysis import CalculusPolicy, DifferentialTransform, QuadratureRule
ParamGroup = _ag.ParamGroup
OptimizerStateDict = _ag.OptimizerStateDict
ForwardDualGuard = _ag.ForwardDualGuard
hvp = _ag.hvp
AdamW = _ag.AdamW
Adam = _ag.Adam
Sgd = _ag.Sgd
Rmsprop = _ag.Rmsprop
Adagrad = _ag.Adagrad
Adadelta = _ag.Adadelta
NAdam = _ag.NAdam
RAdam = _ag.RAdam
Lion = _ag.Lion
Adafactor = _ag.Adafactor
Muon = _ag.Muon
Lbfgs = _ag.Lbfgs
GradScaler = _ag.GradScaler
GradAccumulator = _ag.GradAccumulator
AsyncGradOffloader = _ag.AsyncGradOffloader
Sam = _ag.Sam
clip_grad_norm = _ag.clip_grad_norm
muon_newton_schulz_5 = _ag.muon_newton_schulz_5
CosineWarmupScheduler = _ag.CosineWarmupScheduler
StepLR = _ag.StepLR
MultiStepLR = _ag.MultiStepLR
ExponentialLR = _ag.ExponentialLR
LinearLR = _ag.LinearLR
PolynomialLR = _ag.PolynomialLR
OneCycleLR = _ag.OneCycleLR
CosineAnnealingWarmRestarts = _ag.CosineAnnealingWarmRestarts
ReduceLROnPlateau = _ag.ReduceLROnPlateau
DualTensor = _ag.DualTensor
jvp = _ag.jvp
kth_directional_derivative = _ag.kth_directional_derivative
pinn_pde_derivatives = _ag.pinn_pde_derivatives
ImplicitIftSolver = _ag.ImplicitIftSolver
NeuralOdeAdjoint = _ag.NeuralOdeAdjoint

__all__ = [
    "ParamId",
    "GradPolicy",
    "GradMap",
    "AnalysisEngine",
    "AnalysisEngineSession",
    "CalculusEngine",
    "CalculusEngineSession",
    "GradEngine",
    "GradEngineSession",
    "LossValue",
    "quadrature_nodes_weights",
    "get_active_engine",
    "analysis_engine",
    "calculus_engine",
    "grad_engine",
    "no_grad",
    "Tape",
    "TrackedTensor",
    "GradStore",
    "CalculusNodeInfo",
    "CalculusPolicy",
    "QuadratureRule",
    "DifferentialTransform",
    "ParamGroup",
    "OptimizerStateDict",
    "ForwardDualGuard",
    "hvp",
    "AdamW",
    "Adam",
    "Sgd",
    "Rmsprop",
    "Adagrad",
    "Adadelta",
    "NAdam",
    "RAdam",
    "Lion",
    "Adafactor",
    "Muon",
    "Lbfgs",
    "GradScaler",
    "GradAccumulator",
    "AsyncGradOffloader",
    "Sam",
    "clip_grad_norm",
    "muon_newton_schulz_5",
    "CosineWarmupScheduler",
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "LinearLR",
    "PolynomialLR",
    "OneCycleLR",
    "CosineAnnealingWarmRestarts",
    "ReduceLROnPlateau",
    "DualTensor",
    "jvp",
    "kth_directional_derivative",
    "pinn_pde_derivatives",
    "ImplicitIftSolver",
    "NeuralOdeAdjoint",
]
