use std::collections::BTreeMap;

use super::types::{
    CanonicalDType, FrameworkDialect, GraphOp, IrNode, LayerKind, LayerSpec, ParamRole, ParamSpec,
    RewriteRecord, SynopCanonicalModel, TensorLayout, TensorPort, TranslateError, TranslateResult,
};

impl SynopCanonicalModel {
    /// Parses a `SynopCanonicalModel` from strict RFC 8259 JSON (zero external crates).
    pub fn from_json(raw: &str) -> TranslateResult<Self> {
        let val = parse_json(raw)?;
        let obj = val
            .as_obj()
            .ok_or_else(|| TranslateError::ParseError("root must be a JSON object".to_owned()))?;
        let name = obj
            .get("name")
            .and_then(JsonVal::as_str)
            .unwrap_or("SynopModel")
            .to_owned();
        let source_dialect = obj
            .get("source_dialect")
            .and_then(JsonVal::as_str)
            .map(FrameworkDialect::parse)
            .transpose()?
            .unwrap_or(FrameworkDialect::SynopRust);
        let architecture_family = obj
            .get("architecture_family")
            .and_then(JsonVal::as_str)
            .unwrap_or("custom")
            .to_owned();
        let mut model = Self::new(name, source_dialect, architecture_family);
        if let Some(v) = obj.get("schema_version").and_then(JsonVal::as_u64) {
            model.schema_version = v as u32;
        }
        if let Some(arr) = obj.get("inputs").and_then(JsonVal::as_arr) {
            for item in arr {
                model.inputs.push(parse_port(item)?);
            }
        }
        if let Some(arr) = obj.get("outputs").and_then(JsonVal::as_arr) {
            for item in arr {
                model.outputs.push(parse_port(item)?);
            }
        }
        if let Some(arr) = obj.get("layers").and_then(JsonVal::as_arr) {
            for item in arr {
                model.layers.push(parse_layer(item)?);
            }
        }
        if let Some(arr) = obj.get("nodes").and_then(JsonVal::as_arr) {
            for item in arr {
                model.nodes.push(parse_node(item)?);
            }
        }
        if let Some(arr) = obj.get("params").and_then(JsonVal::as_arr) {
            for item in arr {
                model.params.push(parse_param(item)?);
            }
        }
        if let Some(meta) = obj.get("metadata").and_then(JsonVal::as_obj) {
            for (k, v) in meta {
                let sv = match v {
                    JsonVal::Str(s) => s.clone(),
                    JsonVal::Num(n) => format!("{n}"),
                    JsonVal::Bool(b) => b.to_string(),
                    _ => continue,
                };
                model.metadata.insert(k.clone(), sv);
            }
        }
        if let Some(arr) = obj.get("rewrites").and_then(JsonVal::as_arr) {
            for item in arr {
                if let Some(ro) = item.as_obj() {
                    model.rewrites.push(RewriteRecord {
                        kind: ro.get("kind").and_then(JsonVal::as_str).unwrap_or("").to_owned(),
                        location: ro
                            .get("location")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        detail: ro
                            .get("detail")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                    });
                }
            }
        }
        if model.params.is_empty() && !model.layers.is_empty() {
            model.synthesize_canonical_params();
        }
        Ok(model)
    }
}

#[derive(Debug, Clone)]
pub(crate) enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub(crate) fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub(crate) fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub(crate) fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|v| v as i64)
    }
    pub(crate) fn as_u64(&self) -> Option<u64> {
        self.as_f64().filter(|&v| v >= 0.0).map(|v| v as u64)
    }
    pub(crate) fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }
    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> TranslateResult<JsonVal> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(TranslateError::ParseError(format!(
                "unexpected JSON char '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(TranslateError::ParseError("unexpected EOF in JSON".to_owned())),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> TranslateResult<JsonVal> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(TranslateError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_str(&mut self) -> TranslateResult<String> {
        if self.peek() != Some(b'"') {
            return Err(TranslateError::ParseError("expected '\"'".to_owned()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| TranslateError::ParseError("unterminated escape".to_owned()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| TranslateError::ParseError("bad \\u escape".to_owned()))?;
                        self.pos += 4;
                        let hs = core::str::from_utf8(hex)
                            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
                        let code = u32::from_str_radix(hs, 16)
                            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.pos - 1;
                let rest = &self.bytes[start..];
                let s = core::str::from_utf8(rest)
                    .map_err(|e| TranslateError::ParseError(format!("invalid UTF-8: {e}")))?;
                let ch = s
                    .chars()
                    .next()
                    .ok_or_else(|| TranslateError::ParseError("empty UTF-8".to_owned()))?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err(TranslateError::ParseError("unterminated string".to_owned()))
    }

    fn parse_num(&mut self) -> TranslateResult<JsonVal> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
        let n = s
            .parse::<f64>()
            .map_err(|e| TranslateError::ParseError(format!("bad JSON number `{s}`: {e}")))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> TranslateResult<JsonVal> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => {
                    return Err(TranslateError::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_obj(&mut self) -> TranslateResult<JsonVal> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(TranslateError::ParseError(format!(
                    "expected ':' at byte {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => {
                    return Err(TranslateError::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

pub(crate) fn parse_json(raw: &str) -> TranslateResult<JsonVal> {
    let mut p = JsonParser::new(raw);
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(TranslateError::ParseError(format!(
            "trailing bytes after JSON value at byte {}",
            p.pos
        )));
    }
    Ok(val)
}

fn parse_i64_vec(v: Option<&JsonVal>) -> Vec<i64> {
    v.and_then(JsonVal::as_arr)
        .map(|a| a.iter().filter_map(JsonVal::as_i64).collect())
        .unwrap_or_default()
}

fn parse_port(v: &JsonVal) -> TranslateResult<TensorPort> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("port must be object".to_owned()))?;
    let name = o.get("name").and_then(JsonVal::as_str).unwrap_or("x").to_owned();
    let shape = parse_i64_vec(o.get("shape"));
    let dtype = o
        .get("dtype")
        .and_then(JsonVal::as_str)
        .map(CanonicalDType::parse)
        .unwrap_or(CanonicalDType::F32);
    Ok(TensorPort { name, shape, dtype })
}

fn parse_param(v: &JsonVal) -> TranslateResult<ParamSpec> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("param must be object".to_owned()))?;
    Ok(ParamSpec {
        name: o.get("name").and_then(JsonVal::as_str).unwrap_or("").to_owned(),
        shape: parse_i64_vec(o.get("shape")),
        dtype: o
            .get("dtype")
            .and_then(JsonVal::as_str)
            .map(CanonicalDType::parse)
            .unwrap_or(CanonicalDType::F32),
        role: o
            .get("role")
            .and_then(JsonVal::as_str)
            .map(ParamRole::parse)
            .unwrap_or(ParamRole::Weight),
        layout: o
            .get("layout")
            .and_then(JsonVal::as_str)
            .map(TensorLayout::parse)
            .unwrap_or(TensorLayout::RowMajor),
        tied_to: o.get("tied_to").and_then(JsonVal::as_str).map(ToOwned::to_owned),
    })
}

fn parse_layer(v: &JsonVal) -> TranslateResult<LayerSpec> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("layer must be object".to_owned()))?;
    let name = o.get("name").and_then(JsonVal::as_str).unwrap_or("layer").to_owned();
    let kind_s = o.get("kind").and_then(JsonVal::as_str).unwrap_or("custom");
    let kind = match kind_s {
        "linear" => LayerKind::Linear {
            in_features: o.get("in_features").and_then(JsonVal::as_usize).unwrap_or(1),
            out_features: o.get("out_features").and_then(JsonVal::as_usize).unwrap_or(1),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "embedding" => LayerKind::Embedding {
            vocab_size: o.get("vocab_size").and_then(JsonVal::as_usize).unwrap_or(1),
            embed_dim: o.get("embed_dim").and_then(JsonVal::as_usize).unwrap_or(1),
        },
        "rmsnorm" => LayerKind::RmsNorm {
            dim: o.get("dim").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-6),
        },
        "layernorm" => LayerKind::LayerNorm {
            dim: o.get("dim").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-5),
            elementwise_affine: o
                .get("elementwise_affine")
                .and_then(JsonVal::as_bool)
                .unwrap_or(true),
        },
        "groupnorm" => LayerKind::GroupNorm {
            num_groups: o.get("num_groups").and_then(JsonVal::as_usize).unwrap_or(1),
            num_channels: o.get("num_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-5),
        },
        "conv2d" => LayerKind::Conv2d {
            in_channels: o.get("in_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            out_channels: o.get("out_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            kernel_h: o.get("kernel_h").and_then(JsonVal::as_usize).unwrap_or(3),
            kernel_w: o.get("kernel_w").and_then(JsonVal::as_usize).unwrap_or(3),
            stride_h: o.get("stride_h").and_then(JsonVal::as_usize).unwrap_or(1),
            stride_w: o.get("stride_w").and_then(JsonVal::as_usize).unwrap_or(1),
            pad_h: o.get("pad_h").and_then(JsonVal::as_usize).unwrap_or(0),
            pad_w: o.get("pad_w").and_then(JsonVal::as_usize).unwrap_or(0),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "mha" => LayerKind::MultiHeadAttention {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            num_kv_heads: o.get("num_kv_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            head_dim: o.get("head_dim").and_then(JsonVal::as_usize).unwrap_or(16),
            rope_theta: o.get("rope_theta").and_then(JsonVal::as_f64).unwrap_or(10000.0),
            causal: o.get("causal").and_then(JsonVal::as_bool).unwrap_or(true),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "mla" => LayerKind::MlaAttention {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            kv_lora_rank: o.get("kv_lora_rank").and_then(JsonVal::as_usize).unwrap_or(16),
            q_lora_rank: o.get("q_lora_rank").and_then(JsonVal::as_usize).unwrap_or(16),
            rope_head_dim: o.get("rope_head_dim").and_then(JsonVal::as_usize).unwrap_or(16),
        },
        "swiglu_mlp" => LayerKind::SwiGluMlp {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "gelu_mlp" => LayerKind::GeluMlp {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "moe" => LayerKind::MoeBlock {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            num_experts: o.get("num_experts").and_then(JsonVal::as_usize).unwrap_or(4),
            top_k: o.get("top_k").and_then(JsonVal::as_usize).unwrap_or(2),
        },
        "ssm_mamba" => LayerKind::SsmMamba {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            state_size: o.get("state_size").and_then(JsonVal::as_usize).unwrap_or(16),
            conv_kernel: o.get("conv_kernel").and_then(JsonVal::as_usize).unwrap_or(4),
        },
        "transformer_block" => LayerKind::TransformerBlock {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            num_kv_heads: o.get("num_kv_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            rms_norm_eps: o.get("rms_norm_eps").and_then(JsonVal::as_f64).unwrap_or(1e-6),
            rope_theta: o.get("rope_theta").and_then(JsonVal::as_f64).unwrap_or(10000.0),
            pre_norm: o.get("pre_norm").and_then(JsonVal::as_bool).unwrap_or(true),
            swiglu: o.get("swiglu").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "dropout" => LayerKind::Dropout {
            p: o.get("p").and_then(JsonVal::as_f64).unwrap_or(0.0),
        },
        _ => {
            let mut attrs = BTreeMap::new();
            if let Some(am) = o.get("attrs").and_then(JsonVal::as_obj) {
                for (k, av) in am {
                    if let Some(sv) = av.as_str() {
                        attrs.insert(k.clone(), sv.to_owned());
                    }
                }
            }
            LayerKind::Custom {
                op_name: o
                    .get("op_name")
                    .and_then(JsonVal::as_str)
                    .unwrap_or(kind_s)
                    .to_owned(),
                attrs,
            }
        }
    };
    Ok(LayerSpec { name, kind })
}

fn parse_node(v: &JsonVal) -> TranslateResult<IrNode> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("node must be object".to_owned()))?;
    let id = o.get("id").and_then(JsonVal::as_str).unwrap_or("n").to_owned();
    let inputs = o
        .get("inputs")
        .and_then(JsonVal::as_arr)
        .map(|a| a.iter().filter_map(JsonVal::as_str).map(ToOwned::to_owned).collect())
        .unwrap_or_default();
    let output_shape = parse_i64_vec(o.get("output_shape"));
    let output_dtype = o
        .get("output_dtype")
        .and_then(JsonVal::as_str)
        .map(CanonicalDType::parse)
        .unwrap_or(CanonicalDType::F32);
    let mask_safe = o.get("mask_safe").and_then(JsonVal::as_bool).unwrap_or(false);
    let op_s = o.get("op").and_then(JsonVal::as_str).unwrap_or("custom");
    let op = match op_s {
        "call_layer" => GraphOp::CallLayer {
            layer_name: o
                .get("layer_name")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_owned(),
        },
        "add" => GraphOp::Add,
        "sub" => GraphOp::Sub,
        "mul" => GraphOp::Mul,
        "matmul" => GraphOp::MatMul {
            transpose_b: o.get("transpose_b").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "scale" => GraphOp::Scale {
            factor: o.get("factor").and_then(JsonVal::as_f64).unwrap_or(1.0),
        },
        "silu" => GraphOp::Silu,
        "gelu" => GraphOp::Gelu,
        "relu" => GraphOp::Relu,
        "tanh" => GraphOp::Tanh,
        "sigmoid" => GraphOp::Sigmoid,
        "softmax" => GraphOp::Softmax {
            dim: o.get("dim").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "log_softmax" => GraphOp::LogSoftmax {
            dim: o.get("dim").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "reshape" => GraphOp::Reshape {
            shape: parse_i64_vec(o.get("shape")),
        },
        "transpose" => GraphOp::Transpose {
            dim0: o.get("dim0").and_then(JsonVal::as_i64).unwrap_or(-2) as i32,
            dim1: o.get("dim1").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "causal_mask" => GraphOp::CausalMask,
        "residual_add" => GraphOp::ResidualAdd,
        "random_normal" => GraphOp::RandomNormal {
            prng_key: o
                .get("prng_key")
                .and_then(JsonVal::as_str)
                .unwrap_or("synop_prng_0")
                .to_owned(),
            shape: parse_i64_vec(o.get("shape")),
        },
        "inplace_flagged" => GraphOp::InPlaceFlagged {
            original_op: o
                .get("original_op")
                .and_then(JsonVal::as_str)
                .unwrap_or("add_")
                .to_owned(),
        },
        _ => {
            let mut attrs = BTreeMap::new();
            if let Some(am) = o.get("attrs").and_then(JsonVal::as_obj) {
                for (k, av) in am {
                    if let Some(sv) = av.as_str() {
                        attrs.insert(k.clone(), sv.to_owned());
                    }
                }
            }
            GraphOp::CustomOp {
                name: o.get("name").and_then(JsonVal::as_str).unwrap_or(op_s).to_owned(),
                attrs,
            }
        }
    };
    Ok(IrNode {
        id,
        op,
        inputs,
        output_shape,
        output_dtype,
        mask_safe,
    })
}
