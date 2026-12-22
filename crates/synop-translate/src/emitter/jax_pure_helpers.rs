use super::helpers::UsedHelpers;

pub(super) fn emit_jax_pure_helpers(s: &mut String, h: &UsedHelpers) {
    let needs_linear = h.linear
        || h.mha
        || h.mla
        || h.swiglu
        || h.gelu_mlp
        || h.moe
        || h.ssm
        || h.transformer_block;

    if needs_linear {
        s.push_str(
r#"def _init_linear(key: jax.Array, in_features: int, out_features: int, bias: bool = True) -> dict[str, jax.Array]:
    kernel = jax.random.normal(key, (in_features, out_features), dtype=jnp.float32) / math.sqrt(float(in_features))
    out: dict[str, jax.Array] = {"kernel": kernel}
    if bias:
        out["bias"] = jnp.zeros((out_features,), dtype=jnp.float32)
    return out


def _linear_apply(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    y = jnp.matmul(x, p["kernel"])
    if "bias" in p:
        y = y + p["bias"]
    return y


"#,
        );
    }
    if h.rmsnorm {
        s.push_str(
r#"def _rmsnorm_apply(p: dict[str, jax.Array], x: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return normed.astype(x.dtype) * p["weight"]


"#,
        );
    }
    if h.layernorm {
        s.push_str(
r#"def _layernorm_apply(p: dict[str, jax.Array], x: jax.Array, eps: float = 1e-5) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    normed = ((xf - mean) * lax.rsqrt(var + eps)).astype(x.dtype)
    if "weight" in p:
        normed = normed * p["weight"]
    if "bias" in p:
        normed = normed + p["bias"]
    return normed


"#,
        );
    }
    if h.groupnorm {
        s.push_str(
r#"def _groupnorm_apply(
    p: dict[str, jax.Array],
    x: jax.Array,
    num_groups: int,
    eps: float = 1e-5,
) -> jax.Array:
    orig_shape = x.shape
    c = orig_shape[1]
    grouped = x.reshape((orig_shape[0], num_groups, c // num_groups, -1)).astype(jnp.float32)
    mean = jnp.mean(grouped, axis=(2, 3), keepdims=True)
    var = jnp.var(grouped, axis=(2, 3), keepdims=True)
    normed = ((grouped - mean) * lax.rsqrt(var + eps)).reshape(orig_shape).astype(x.dtype)
    view_shape = (1, c) + (1,) * (x.ndim - 2)
    return normed * p["weight"].reshape(view_shape) + p["bias"].reshape(view_shape)


"#,
        );
    }
    if h.conv2d {
        s.push_str(
r#"def _init_conv2d(
    key: jax.Array,
    in_channels: int,
    out_channels: int,
    kernel_h: int,
    kernel_w: int,
    bias: bool = True,
) -> dict[str, jax.Array]:
    fan_in = float(in_channels * kernel_h * kernel_w)
    kernel = jax.random.normal(key, (kernel_h, kernel_w, in_channels, out_channels), dtype=jnp.float32) / math.sqrt(fan_in)
    out: dict[str, jax.Array] = {"kernel": kernel}
    if bias:
        out["bias"] = jnp.zeros((out_channels,), dtype=jnp.float32)
    return out


def _conv2d_nchw_apply(
    p: dict[str, jax.Array],
    x: jax.Array,
    strides: tuple[int, int],
    padding: tuple[tuple[int, int], tuple[int, int]],
) -> jax.Array:
    nhwc = jnp.transpose(x, (0, 2, 3, 1))
    y = lax.conv_general_dilated(
        nhwc,
        p["kernel"],
        window_strides=strides,
        padding=padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    if "bias" in p:
        y = y + p["bias"]
    return jnp.transpose(y, (0, 3, 1, 2))


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"def _init_swiglu(key: jax.Array, hidden_size: int, intermediate_size: int, bias: bool = False) -> dict[str, Any]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "gate_proj": _init_linear(k1, hidden_size, intermediate_size, bias=bias),
        "up_proj": _init_linear(k2, hidden_size, intermediate_size, bias=bias),
        "down_proj": _init_linear(k3, intermediate_size, hidden_size, bias=bias),
    }


def _swiglu_apply(p: dict[str, Any], x: jax.Array) -> jax.Array:
    gate = _linear_apply(p["gate_proj"], x)
    up = _linear_apply(p["up_proj"], x)
    return _linear_apply(p["down_proj"], jnn.silu(gate) * up)


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"def _init_gelu_mlp(key: jax.Array, hidden_size: int, intermediate_size: int, bias: bool = True) -> dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    return {
        "fc1": _init_linear(k1, hidden_size, intermediate_size, bias=bias),
        "fc2": _init_linear(k2, intermediate_size, hidden_size, bias=bias),
    }


def _gelu_mlp_apply(p: dict[str, Any], x: jax.Array) -> jax.Array:
    return _linear_apply(p["fc2"], jnn.gelu(_linear_apply(p["fc1"], x)))


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"def _init_mha(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    bias: bool = False,
) -> dict[str, Any]:
    kq, kk, kv, ko = jax.random.split(key, 4)
    return {
        "q_proj": _init_linear(kq, hidden_size, num_heads * head_dim, bias=bias),
        "k_proj": _init_linear(kk, hidden_size, num_kv_heads * head_dim, bias=bias),
        "v_proj": _init_linear(kv, hidden_size, num_kv_heads * head_dim, bias=bias),
        "o_proj": _init_linear(ko, num_heads * head_dim, hidden_size, bias=bias),
    }


def _mha_apply(
    p: dict[str, Any],
    x: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float = 10000.0,
    causal: bool = True,
) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, _ = x.shape
    q = jnp.transpose(_linear_apply(p["q_proj"], x).reshape((b, s, num_heads, head_dim)), (0, 2, 1, 3))
    k = jnp.transpose(_linear_apply(p["k_proj"], x).reshape((b, s, num_kv_heads, head_dim)), (0, 2, 1, 3))
    v = jnp.transpose(_linear_apply(p["v_proj"], x).reshape((b, s, num_kv_heads, head_dim)), (0, 2, 1, 3))
    if rope_theta > 0.0:
        q, k = _jax_apply_rope(q, k, rope_theta)
    if num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        k = jnp.repeat(k, rep, axis=1)
        v = jnp.repeat(v, rep, axis=1)
    scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(head_dim))
    if causal:
        scores = _synop_causal_mask(scores)
    out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
    out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, num_heads * head_dim))
    out = _linear_apply(p["o_proj"], out)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"def _init_mla(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    kv_lora_rank: int,
    q_lora_rank: int,
    rope_head_dim: int,
) -> dict[str, Any]:
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    q_out = num_heads * rope_head_dim
    return {
        "q_a_proj": _init_linear(k1, hidden_size, q_lora_rank, bias=False),
        "q_b_proj": _init_linear(k2, q_lora_rank, q_out, bias=False),
        "kv_a_proj": _init_linear(k3, hidden_size, kv_lora_rank + rope_head_dim, bias=False),
        "kv_b_proj": _init_linear(k4, kv_lora_rank + rope_head_dim, q_out * 2, bias=False),
        "o_proj": _init_linear(k5, q_out, hidden_size, bias=False),
    }


def _mla_apply(p: dict[str, Any], x: jax.Array, num_heads: int, rope_head_dim: int) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, _ = x.shape
    q_out = num_heads * rope_head_dim
    q = jnp.transpose(
        _linear_apply(p["q_b_proj"], _linear_apply(p["q_a_proj"], x)).reshape((b, s, num_heads, rope_head_dim)),
        (0, 2, 1, 3),
    )
    kv = _linear_apply(p["kv_b_proj"], _linear_apply(p["kv_a_proj"], x)).reshape((b, s, num_heads, 2, rope_head_dim))
    k = jnp.transpose(kv[:, :, :, 0, :], (0, 2, 1, 3))
    v = jnp.transpose(kv[:, :, :, 1, :], (0, 2, 1, 3))
    q, k = _jax_apply_rope(q, k, 10000.0)
    scores = _synop_causal_mask(jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(rope_head_dim)))
    out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
    out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, q_out))
    out = _linear_apply(p["o_proj"], out)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"def _init_moe(key: jax.Array, hidden_size: int, intermediate_size: int, num_experts: int) -> dict[str, Any]:
    keys = jax.random.split(key, 1 + num_experts * 3)
    experts = []
    for e in range(num_experts):
        base = 1 + e * 3
        experts.append({
            "w1": _init_linear(keys[base], hidden_size, intermediate_size, bias=False),
            "w2": _init_linear(keys[base + 1], intermediate_size, hidden_size, bias=False),
            "w3": _init_linear(keys[base + 2], hidden_size, intermediate_size, bias=False),
        })
    return {
        "gate": _init_linear(keys[0], hidden_size, num_experts, bias=False),
        "experts": experts,
    }


def _moe_apply(p: dict[str, Any], x: jax.Array, top_k: int) -> jax.Array:
    experts = p["experts"]
    num_experts = len(experts)
    k = max(1, min(top_k, num_experts))
    logits = _linear_apply(p["gate"], x)
    top_vals, top_idx = lax.top_k(logits, k)
    weights = jnn.softmax(top_vals, axis=-1)
    outs = [
        _linear_apply(exp["w2"], jnn.silu(_linear_apply(exp["w1"], x)) * _linear_apply(exp["w3"], x))
        for exp in experts
    ]
    stacked = jnp.stack(outs, axis=-2)
    one_hot = jnn.one_hot(top_idx, num_experts)
    routed = jnp.einsum("...ke,...ed->...kd", one_hot, stacked)
    return jnp.sum(routed * weights[..., None], axis=-2)


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"def _init_ssm(key: jax.Array, hidden_size: int, state_size: int, conv_kernel: int) -> dict[str, Any]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "in_proj": _init_linear(k1, hidden_size, hidden_size * 2, bias=False),
        "conv1d": jax.random.normal(k2, (conv_kernel, 1, hidden_size), dtype=jnp.float32) / math.sqrt(float(conv_kernel)),
        "A_log": jnp.zeros((hidden_size, state_size), dtype=jnp.float32),
        "out_proj": _init_linear(k3, hidden_size, hidden_size, bias=False),
    }


def _ssm_apply(p: dict[str, Any], x: jax.Array, conv_kernel: int) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, d = x.shape
    xz = _linear_apply(p["in_proj"], x)
    x_branch, z_branch = jnp.split(xz, 2, axis=-1)
    x_conv = lax.conv_general_dilated(
        x_branch,
        p["conv1d"],
        window_strides=(1,),
        padding=((conv_kernel - 1, 0),),
        feature_group_count=d,
        dimension_numbers=("NTC", "TIO", "NTC"),
    )
    x_act = jnn.silu(x_conv)
    decay = jnp.mean(jnp.exp(-jnp.exp(p["A_log"])), axis=-1)

    def step(carry: jax.Array, xt: jax.Array) -> tuple[jax.Array, jax.Array]:
        nxt = carry * decay + xt
        return nxt, nxt

    _, ys = lax.scan(step, jnp.zeros((b, d), dtype=x.dtype), jnp.swapaxes(x_act, 0, 1))
    y = jnp.swapaxes(ys, 0, 1) * jnn.silu(z_branch)
    out = _linear_apply(p["out_proj"], y)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"def _init_transformer_block(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    swiglu: bool = True,
) -> dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    head_dim = hidden_size // num_heads if num_heads > 0 else hidden_size
    return {
        "input_layernorm": {"weight": jnp.ones((hidden_size,), dtype=jnp.float32)},
        "self_attn": _init_mha(k1, hidden_size, num_heads, num_kv_heads, head_dim, bias=False),
        "post_attention_layernorm": {"weight": jnp.ones((hidden_size,), dtype=jnp.float32)},
        "mlp": (
            _init_swiglu(k2, hidden_size, intermediate_size, bias=False)
            if swiglu
            else _init_gelu_mlp(k2, hidden_size, intermediate_size, bias=False)
        ),
    }


def _transformer_block_apply(
    p: dict[str, Any],
    x: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    pre_norm: bool = True,
    swiglu: bool = True,
) -> jax.Array:
    mlp_fn = _swiglu_apply if swiglu else _gelu_mlp_apply
    if pre_norm:
        n1 = _rmsnorm_apply(p["input_layernorm"], x, eps=rms_norm_eps)
        h = x + _mha_apply(p["self_attn"], n1, num_heads, num_kv_heads, head_dim, rope_theta=rope_theta, causal=True)
        n2 = _rmsnorm_apply(p["post_attention_layernorm"], h, eps=rms_norm_eps)
        return h + mlp_fn(p["mlp"], n2)
    a = _mha_apply(p["self_attn"], x, num_heads, num_kv_heads, head_dim, rope_theta=rope_theta, causal=True)
    h = _rmsnorm_apply(p["input_layernorm"], x + a, eps=rms_norm_eps)
    return _rmsnorm_apply(p["post_attention_layernorm"], h + mlp_fn(p["mlp"], h), eps=rms_norm_eps)


"#,
        );
    }
    if h.dropout {
        s.push_str(
r#"def _dropout_apply(
    x: jax.Array,
    rate: float,
    rng: jax.Array | None = None,
    deterministic: bool = True,
) -> jax.Array:
    if deterministic or rate <= 0.0 or rng is None:
        return x
    keep_prob = 1.0 - rate
    mask = jax.random.bernoulli(rng, p=keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, 0.0)


"#,
        );
    }
}
