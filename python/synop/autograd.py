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
    "checkpoint_sequential",
]


def _run_stage_vjp_backward(
    stage_fn,
    stage_input,
    *,
    need_input_grad: bool,
    device,
    loss_fn=None,
    target=None,
    upstream_grad=None,
):
    """Shared exact GPU-native VJP backward helper for Activation Checkpointing & PP 1F1B.

    Runs `stage_fn(stage_input)` inside `grad_engine(device=device)`, either computing `loss_fn`
    at the terminal stage or injecting `upstream_grad` via exact MSE surrogate
    `d/dy MSE(y, stop(y) - (N/2) * g) == g`, and returns `(input_grad_or_None, scalar_loss)`.
    """
    import synop

    loss_val = 0.0
    with synop.grad_engine(device=device) as eng:
        in_param = synop.nn.Parameter(stage_input, requires_grad=need_input_grad)
        if need_input_grad:
            tape = eng.ensure_tape()
            cur = tape.leaf(in_param.data, requires_grad=True)
            eng.record_param_leaf(in_param, cur)
        else:
            cur = stage_input

        out = stage_fn(cur)
        if loss_fn is not None:
            loss = loss_fn(out, target)
            loss_val = float(loss.item())
        else:
            g_local = upstream_grad.to(device)
            out_raw = out.tensor() if callable(getattr(out, "tensor", None)) else out
            scaled_g = synop.Tensor.from_list(
                [v * (0.5 * float(g_local.numel)) for v in g_local.to("cpu").tolist()],
                list(g_local.shape),
            ).to(device) if not hasattr(g_local, "scale") else g_local.scale(0.5 * float(g_local.numel))
            loss = synop.functional.mse_loss(out, out_raw - scaled_g)
        loss.backward()

    return (in_param.grad if need_input_grad else None), loss_val


def checkpoint_sequential(
    modules,
    segments: int,
    x,
    target,
    loss_fn,
    *,
    device=None,
) -> float:
    """Activation Checkpointing (`O(sqrt(L))` VRAM) for sequential layer stacks.

    Runs forward pass saving ONLY segment boundary tensors (discarding all intermediate layer
    activations), then recomputes each segment in reverse order during backward and propagates
    exact GPU-native activation gradients across segment boundaries.

    Returns the scalar loss value as `float`, with exact `.grad` populated on all parameters.
    """
    mods = list(modules)
    n = len(mods)
    if n == 0:
        raise ValueError("checkpoint_sequential requires at least 1 module")
    n_seg = max(1, min(int(segments), n))
    seg_size = (n + n_seg - 1) // n_seg
    seg_groups = [mods[i : i + seg_size] for i in range(0, n, seg_size)]

    dev_spec = device if device is not None else x.device

    # 1. Forward pass without recording autograd tape: store ONLY segment boundary inputs.
    boundaries = []
    h = x
    for s_idx, group in enumerate(seg_groups):
        boundaries.append(h)
        if s_idx < len(seg_groups) - 1:
            for mod in group:
                h = mod(h)

    # 2. Reverse-segment recompute + exact VJP handoff via shared `_run_stage_vjp_backward`.
    upstream_grad = None
    loss_val = 0.0
    for s_idx in range(len(seg_groups) - 1, -1, -1):
        group = seg_groups[s_idx]
        for mod in group:
            for p in mod.parameters():
                p.grad = None

        def _run_group(inp, _grp=group):
            cur = inp
            for m in _grp:
                cur = m(cur)
            return cur

        is_last = s_idx == len(seg_groups) - 1
        upstream_grad, seg_loss = _run_stage_vjp_backward(
            _run_group,
            boundaries[s_idx],
            need_input_grad=(s_idx > 0),
            device=dev_spec,
            loss_fn=loss_fn if is_last else None,
            target=target if is_last else None,
            upstream_grad=None if is_last else upstream_grad,
        )
        if is_last:
            loss_val = seg_loss

    return loss_val
