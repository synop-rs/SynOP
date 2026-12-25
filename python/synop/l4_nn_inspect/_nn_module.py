"""PyTorch-style `Parameter`, `Module`, `Sequential`, activations, and `functional` backed by Rust `GradEngine`."""

from __future__ import annotations

from typing import Any, Callable, Iterator

from synop.l4_nn_inspect import functional
from synop._core import Tensor, autograd as _ag, compute as _compute, nn as _nn
from synop.l3_tensor_math.engine import (
    AnalysisEngineSession,
    ParamId,
    get_active_engine,
    has_active_engine,
    no_grad,
)

_TrackedTensor = _ag.TrackedTensor


class Parameter:
    """Trainable tensor bound to a stable Rust `ParamId` and optional mathematical `SpaceSpec`."""

    def __init__(
        self,
        data: Tensor,
        requires_grad: bool = True,
        *,
        space: Any | None = None,
        on_update: Callable[[Tensor], None] | None = None,
    ) -> None:
        self.id = ParamId.next()
        self._data = data
        self.requires_grad = bool(requires_grad)
        self.space = space if space is not None else _ag.SpaceSpec.free()
        self.grad: Tensor | None = None
        self._on_update = on_update

    @property
    def data(self) -> Tensor:
        return self._data

    @property
    def differential(self) -> Any:
        """Returns a first-class `Differential` wrapping this parameter's reverse-mode VJP, or None."""
        if self.grad is None:
            return None
        from synop.l3_tensor_math.analysis import Differential

        return Differential(vjp=self.grad, order=1, tag="vjp")

    def set_data(self, tensor: Tensor) -> None:
        self._data = tensor
        if self._on_update is not None:
            self._on_update(tensor)

    @property
    def shape(self) -> list[int]:
        return list(self._data.shape)

    @property
    def device(self) -> Any:
        return self._data.device

    def to(self, device: Any = None, dtype: Optional[str] = None) -> "Parameter":
        """Moves this parameter's tensor (and attached grad, if any) to `device` and/or casts to `dtype`."""
        t = self._data
        if device is not None:
            t = t.to(device)
        if dtype is not None:
            t = t.cast(dtype)
        self.set_data(t)
        if self.grad is not None:
            g = self.grad
            if device is not None:
                g = g.to(device)
            if dtype is not None:
                g = g.cast(dtype)
            self.grad = g
        return self

    def bfloat16(self) -> "Parameter":
        return self.to(dtype="bf16")

    def float(self) -> "Parameter":
        return self.to(dtype="f32")

    def cpu(self) -> "Parameter":
        return self.to("cpu")

    def freeze(self) -> None:
        self.requires_grad = False

    def unfreeze(self) -> None:
        self.requires_grad = True

    def __deepcopy__(self, memo: dict[int, Any]) -> "Parameter":
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

        cloned = _from_np(_to_np(self._data).copy(), device=_tensor_device(self._data))
        return Parameter(cloned, requires_grad=self.requires_grad, space=self.space)

    def __repr__(self) -> str:
        return (
            f"Parameter(id={int(self.id)}, shape={self.shape}, "
            f"requires_grad={self.requires_grad})"
        )


class Module:
    """Base class for composable neural network modules with automatic `GradEngine` integration."""

    def __init__(self) -> None:
        # None = follow scoped `with synop.calculus_engine(...)`; True = explicit train; False = eval
        object.__setattr__(self, "_training", None)
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_engine", None)

    def bind_engine(self, engine: AnalysisEngineSession) -> "Module":
        """Binds this module (and all child modules) to a specific `AnalysisEngineSession`."""
        object.__setattr__(self, "_engine", engine)
        for m in object.__getattribute__(self, "_modules").values():
            m.bind_engine(engine)
        return self

    @property
    def engine(self) -> AnalysisEngineSession:
        bound = object.__getattribute__(self, "_engine")
        return bound if bound is not None else get_active_engine()

    def train_step(
        self,
        optimizer: Any,
        x: Any,
        targets: Tensor,
        loss_fn: Callable[[Any, Tensor], Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Executes a complete `CalculusEngine`-controlled training step directly from `nn.Module`."""
        fn = loss_fn if loss_fn is not None else functional.cross_entropy
        with self.engine.activate():
            self.train(True)
            optimizer.zero_grad()
            logits = self(x)
            loss = fn(logits, targets)
            loss.backward()
            outcome = optimizer.step()
            return loss.item(), outcome

    def integrate_output(
        self,
        input_fn: Callable[[float], Tensor],
        a: float,
        b: float,
        *,
        n_panels: int = 8,
        rule: str = "simpson",
    ) -> Tensor:
        """Integrates `self(input_fn(t))` over `[a, b]` using the module's `CalculusEngine`."""
        eng = self.engine
        prev = object.__getattribute__(self, "_training")
        self.eval()
        try:
            with no_grad():
                return eng.integrate_tensor(
                    lambda t: self(input_fn(t)),
                    a,
                    b,
                    n_panels=n_panels,
                    rule=rule,
                )
        finally:
            object.__setattr__(self, "_training", prev)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        params: dict[str, Parameter] = object.__getattribute__(self, "_parameters")
        mods: dict[str, Module] = object.__getattribute__(self, "_modules")
        if isinstance(value, Parameter):
            mods.pop(name, None)
            params[name] = value
        elif isinstance(value, Module):
            params.pop(name, None)
            mods[name] = value
        else:
            params.pop(name, None)
            mods.pop(name, None)
        object.__setattr__(self, name, value)

    @property
    def training(self) -> bool:
        mode = object.__getattribute__(self, "_training")
        if mode is None:
            return has_active_engine() and get_active_engine().is_grad_enabled
        return bool(mode)

    def _should_track(self, x: Any) -> bool:
        if isinstance(x, _TrackedTensor):
            return True
        mode = object.__getattribute__(self, "_training")
        if mode is False:
            return False
        bound = object.__getattribute__(self, "_engine")
        if mode is True:
            return (bound if bound is not None else get_active_engine()).is_grad_enabled
        if bound is not None:
            return bound.is_grad_enabled
        return has_active_engine() and get_active_engine().is_grad_enabled

    def train(self, mode: bool = True) -> "Module":
        object.__setattr__(self, "_training", bool(mode))
        for m in object.__getattribute__(self, "_modules").values():
            m.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Parameter]]:
        out: list[tuple[str, Parameter]] = []
        seen: set[int] = set()
        for name, p in object.__getattribute__(self, "_parameters").items():
            full = f"{prefix}.{name}" if prefix else name
            pid = int(p.id)
            if pid not in seen:
                seen.add(pid)
                out.append((full, p))
        for name, m in object.__getattribute__(self, "_modules").items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            for full, p in m.named_parameters(sub_prefix):
                pid = int(p.id)
                if pid not in seen:
                    seen.add(pid)
                    out.append((full, p))
        return out

    def parameters(self) -> list[Parameter]:
        return [p for _, p in self.named_parameters()]

    def freeze(self) -> "Module":
        for p in self.parameters():
            p.freeze()
        return self

    def unfreeze(self) -> "Module":
        for p in self.parameters():
            p.unfreeze()
        return self

    def to(self, device: Any = None, dtype: Optional[str] = None) -> "Module":
        """Moves all parameters in this module to `device` and/or casts them to `dtype`."""
        for p in self.parameters():
            p.to(device=device, dtype=dtype)
        return self

    def bfloat16(self) -> "Module":
        return self.to(dtype="bf16")

    def half(self) -> "Module":
        return self.to(dtype="f16")

    def float(self) -> "Module":
        return self.to(dtype="f32")

    def cpu(self) -> "Module":
        return self.to("cpu")

    def accel(self, device: Any = None) -> "Module":
        """Moves all parameters to the best available hardware accelerator (`"auto"` by default) without vendor lock-in."""
        return self.to("auto" if device is None else device)

    def register_parameter(self, name: str, param: Optional[Parameter]) -> None:
        params = object.__getattribute__(self, "_parameters")
        if param is None:
            params.pop(name, None)
        else:
            params[name] = param
        object.__setattr__(self, name, param)

    def register_buffer(self, name: str, tensor: Optional[Tensor]) -> None:
        bufs = object.__getattribute__(self, "_buffers")
        if tensor is None:
            bufs.pop(name, None)
        else:
            bufs[name] = tensor
        object.__setattr__(self, name, tensor)

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        out: list[tuple[str, Tensor]] = []
        bufs = getattr(self, "_buffers", {})
        for name, b in bufs.items():
            full = f"{prefix}.{name}" if prefix else name
            out.append((full, b))
        for name, m in object.__getattribute__(self, "_modules").items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            out.extend(m.named_buffers(sub_prefix))
        return out

    def buffers(self) -> list[Tensor]:
        return [b for _, b in self.named_buffers()]

    def named_children(self) -> list[tuple[str, "Module"]]:
        return list(object.__getattribute__(self, "_modules").items())

    def children(self) -> list["Module"]:
        return [m for _, m in self.named_children()]

    def named_modules(self, prefix: str = "") -> list[tuple[str, "Module"]]:
        out: list[tuple[str, "Module"]] = [(prefix, self)]
        for name, m in object.__getattribute__(self, "_modules").items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            out.extend(m.named_modules(sub_prefix))
        return out

    def modules(self) -> list["Module"]:
        return [m for _, m in self.named_modules()]

    def apply(self, fn: Callable[["Module"], Any]) -> "Module":
        for m in self.children():
            m.apply(fn)
        fn(self)
        return self

    def state_dict(self) -> dict[str, Tensor]:
        sd = {name: p.data for name, p in self.named_parameters()}
        for name, b in self.named_buffers():
            sd[name] = b
        return sd

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> tuple[list[str], list[str]]:
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

        param_map = dict(self.named_parameters())
        buf_map = dict(self.named_buffers())
        missing: list[str] = []
        unexpected = [k for k in state_dict if k not in param_map and k not in buf_map]
        for k, p in param_map.items():
            if k in state_dict:
                v = state_dict[k]
                t = v if isinstance(v, Tensor) else _from_np(_to_np(v), device=_tensor_device(p.data))
                p.set_data(t)
            else:
                missing.append(k)
        for k, b in buf_map.items():
            if k in state_dict:
                v = state_dict[k]
                t = v if isinstance(v, Tensor) else _from_np(_to_np(v), device=_tensor_device(b))
                # Update buffer on owning module
                parts = k.split(".")
                owner: Any = self
                for part in parts[:-1]:
                    owner = object.__getattribute__(owner, "_modules")[part]
                owner.register_buffer(parts[-1], t)
            else:
                missing.append(k)
        if strict and (missing or unexpected):
            raise RuntimeError(f"load_state_dict mismatch: missing={missing}, unexpected={unexpected}")
        return missing, unexpected

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class Linear(Module):
    """PyTorch-style `Linear` backed by Rust `synop_nn::Linear` and `GradEngine`.

    Preserves 100% compatibility with low-level `forward_train(tape, tx)`, `weight`, `bias`,
    `set_weight`, `set_bias`, and `quantize_block`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        seed: int = 42,
        *,
        device: Any = None,
    ) -> None:
        super().__init__()
        self._inner = _nn.Linear(in_features, out_features, bias=bias, seed=seed)
        self._weight_param = Parameter(
            self._inner.weight,
            requires_grad=True,
            on_update=self._inner.set_weight,
        )
        self._parameters["weight"] = self._weight_param
        if self._inner.bias is not None:
            self._bias_param: Parameter | None = Parameter(
                self._inner.bias,
                requires_grad=True,
                on_update=self._inner.set_bias,
            )
            self._parameters["bias"] = self._bias_param
        else:
            self._bias_param = None
        if device is not None:
            self.to(device)

    @property
    def in_features(self) -> int:
        return int(self._inner.in_features)

    @property
    def out_features(self) -> int:
        return int(self._inner.out_features)

    @property
    def weight(self) -> Tensor:
        return self._inner.weight

    @property
    def bias(self) -> Tensor | None:
        return self._inner.bias

    @property
    def weight_param(self) -> Parameter:
        return self._weight_param

    @property
    def bias_param(self) -> Parameter | None:
        return self._bias_param

    def set_weight(self, weight: Tensor) -> None:
        self._weight_param.set_data(weight)

    def set_bias(self, bias: Tensor | None = None) -> None:
        self._inner.set_bias(bias)
        if bias is not None and self._bias_param is not None:
            self._bias_param._data = bias

    def forward_train(self, tape: Any, x: Any) -> tuple[Any, list[Any]]:
        return self._inner.forward_train(tape, x)

    def quantize_block(self, scheme: Any) -> Any:
        return self._inner.quantize_block(scheme)

    def forward(self, x: Any) -> Any:
        if self._should_track(x):
            eng = self.engine
            tape = eng.ensure_tape(device=self._weight_param.device)
            tx = x if isinstance(x, _TrackedTensor) else tape.leaf(x, requires_grad=False)
            y, leaves = self._inner.forward_train(tape, tx)
            eng.record_param_leaf(self._weight_param, leaves[0])
            if self._bias_param is not None and len(leaves) > 1:
                eng.record_param_leaf(self._bias_param, leaves[1])
            return y
        raw_x = x.tensor() if isinstance(x, _TrackedTensor) else x
        return self._inner.forward(raw_x)

    def __deepcopy__(self, memo: dict[int, Any]) -> "Linear":
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

        has_bias = "bias" in object.__getattribute__(self, "_parameters")
        clone = Linear(self.in_features, self.out_features, bias=has_bias)
        w_src = object.__getattribute__(self, "_parameters")["weight"]
        w_dst = object.__getattribute__(clone, "_parameters")["weight"]
        w_dst.set_data(_from_np(_to_np(w_src.data).copy(), device=_tensor_device(w_src.data)))
        if has_bias:
            b_src = object.__getattribute__(self, "_parameters")["bias"]
            b_dst = object.__getattribute__(clone, "_parameters")["bias"]
            b_dst.set_data(_from_np(_to_np(b_src.data).copy(), device=_tensor_device(b_src.data)))
        return clone

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self._bias_param is not None})"
        )


def _apply_activation(x: Any, op_name: str, track: bool) -> Any:
    if isinstance(x, _TrackedTensor) or track:
        eng = get_active_engine()
        tape = eng.ensure_tape()
        tx = x if isinstance(x, _TrackedTensor) else tape.leaf(x, requires_grad=False)
        return getattr(tape, op_name)(tx)
    raw_x = x.tensor() if isinstance(x, _TrackedTensor) else x
    return _compute.activation(raw_x, op_name)


class ReLU(Module):
    def forward(self, x: Any) -> Any:
        return _apply_activation(x, "relu", self._should_track(x))


class GELU(Module):
    def forward(self, x: Any) -> Any:
        return _apply_activation(x, "gelu", self._should_track(x))


class SiLU(Module):
    def forward(self, x: Any) -> Any:
        return _apply_activation(x, "silu", self._should_track(x))


class Sigmoid(Module):
    def forward(self, x: Any) -> Any:
        return _apply_activation(x, "sigmoid", self._should_track(x))


class Tanh(Module):
    def forward(self, x: Any) -> Any:
        return _apply_activation(x, "tanh", self._should_track(x))


# Declarative inference epilogue fusion rule table: `(producer_type, consumer_type) -> epilogue_name`.
_INFERENCE_EPILOGUE_RULES: dict[tuple[type[Module], type[Module]], str] = {
    (Linear, ReLU): "relu",
    (Linear, GELU): "gelu",
}


class Sequential(Module):
    """Composable sequential container (`nn.Sequential`)."""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self._layer_list: list[Module] = []
        for idx, layer in enumerate(layers):
            self._layer_list.append(layer)
            self._modules[str(idx)] = layer

    def __len__(self) -> int:
        return len(self._layer_list)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._layer_list)

    def __getitem__(self, idx: int) -> Module:
        return self._layer_list[idx]

    def forward(self, x: Any) -> Any:
        cur = x
        layers = self._layer_list
        n = len(layers)
        i = 0
        while i < n:
            layer = layers[i]
            epi = (
                _INFERENCE_EPILOGUE_RULES.get((type(layer), type(layers[i + 1])))
                if i + 1 < n
                else None
            )
            if (
                epi is not None
                and isinstance(layer, Linear)
                and not layer._should_track(cur)
                and isinstance(cur, Tensor)
                and len(cur.shape) >= 2
            ):
                cur = _compute.matmul_epilogue(cur, layer.weight, True, layer.bias, epi, None)
                i += 2
                continue
            cur = layer(cur)
            i += 1
        return cur


class MultiheadAttention(Module):
    """PyTorch-compatible MultiheadAttention with fused single-GEMM QKV projection & FlashAttention-2 BF16."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        is_causal: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.is_causal = is_causal
        # Single fused QKV projection (3x fewer GEMM launches for self-attention!)
        self.qkv_proj = Linear(embed_dim, 3 * embed_dim, bias=bias, seed=seed)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias, seed=seed + 3)

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        is_causal: Optional[bool] = None,
    ) -> Tensor:
        from synop.l2_compute_io import compute as _syn_compute

        causal = self.is_causal if is_causal is None else is_causal
        b, s_q, e = query.shape
        h, d = self.num_heads, self.head_dim

        if key is None and value is None:
            # Fast fused 1-GEMM QKV projection + single-launch split-transpose -> (Q, K, V) [B, H, S, D]!
            qkv = self.qkv_proj(query.reshape([b * s_q, e]))
            q, k, v = _syn_compute.qkv_split_transpose(qkv, b, s_q, h, d)
        else:
            k_in = query if key is None else key
            v_in = query if value is None else value
            s_k = k_in.shape[1]
            wq = self.qkv_proj.weight.slice(0, 0, e)
            wk = self.qkv_proj.weight.slice(0, e, 2 * e)
            wv = self.qkv_proj.weight.slice(0, 2 * e, 3 * e)
            bq = self.qkv_proj.bias.slice(0, 0, e) if self.qkv_proj.bias is not None else None
            bk = self.qkv_proj.bias.slice(0, e, 2 * e) if self.qkv_proj.bias is not None else None
            bv = self.qkv_proj.bias.slice(0, 2 * e, 3 * e) if self.qkv_proj.bias is not None else None
            q = _syn_compute.matmul_epilogue(query.reshape([b * s_q, e]), wq, True, bq, "none").reshape([b, s_q, h, d]).transpose(1, 2)
            k = _syn_compute.matmul_epilogue(k_in.reshape([b * s_k, e]), wk, True, bk, "none").reshape([b, s_k, h, d]).transpose(1, 2)
            v = _syn_compute.matmul_epilogue(v_in.reshape([b * s_k, e]), wv, True, bv, "none").reshape([b, s_k, h, d]).transpose(1, 2)

        attn_out, _ = _syn_compute.sdpa(q, k, v, causal)
        w_dt = str(self.out_proj.weight.dtype)
        if str(attn_out.dtype) != w_dt:
            attn_out = attn_out.cast(w_dt)
        merged = attn_out.transpose(1, 2).reshape([b * s_q, e])
        return self.out_proj(merged).reshape([b, s_q, e])


class TransformerEncoderLayer(Module):
    """Pre-Norm Transformer Encoder Block (Fused QKV MultiheadAttention + Fused FFN + Residuals)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        activation: str = "gelu",
        is_causal: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.self_attn = MultiheadAttention(d_model, nhead, is_causal=is_causal, seed=seed)
        act_layer: Module = GELU() if activation.lower() == "gelu" else ReLU()
        self.ffn = Sequential(
            Linear(d_model, dim_feedforward, seed=seed + 10),
            act_layer,
            Linear(dim_feedforward, d_model, seed=seed + 11),
        )
        self.norm1_gamma = Parameter(Tensor.ones([d_model]))
        self.norm2_gamma = Parameter(Tensor.ones([d_model]))

    def _norm(self, x: Tensor, gamma: Tensor) -> Tensor:
        x_dt = str(x.dtype)
        g = gamma if str(gamma.dtype) == x_dt else gamma.cast(x_dt)
        if x_dt in ("f32", "float32", "bf16", "bfloat16"):
            return _compute.rmsnorm(x, g, 1e-5)
        return _compute.rmsnorm(x.cast("f32"), gamma.cast("f32"), 1e-5).cast(x_dt)

    def forward(self, src: Tensor, is_causal: Optional[bool] = None) -> Tensor:
        b, s, d = src.shape
        x1 = self._norm(src.reshape([b * s, d]), self.norm1_gamma.data).reshape([b, s, d])
        h = src + self.self_attn(x1, is_causal=is_causal)
        x2 = self._norm(h.reshape([b * s, d]), self.norm2_gamma.data)
        ffn_out = self.ffn(x2).reshape([b, s, d])
        return h + ffn_out


__all__ = [
    "Parameter",
    "Module",
    "Sequential",
    "Linear",
    "ReLU",
    "GELU",
    "SiLU",
    "Sigmoid",
    "Tanh",
    "MultiheadAttention",
    "TransformerEncoderLayer",
    "functional",
]
