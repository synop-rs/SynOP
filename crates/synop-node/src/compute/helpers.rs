use napi::bindgen_prelude::*;

use synop_compute::{
    ActivationOp, AelifParams, BinaryBroadcastOp, CmpOp, InterpolateMode, KvCacheStorageMode,
    LossReduction, PadMode, SpikeResetMode, SurrogateGradKind, UnaryMathOp,
};

pub(super) fn resolve_dim(rank: usize, dim: i32) -> Result<usize> {
    let r = rank as i32;
    let d = if dim < 0 { r + dim } else { dim };
    if d < 0 || d >= r {
        return Err(Error::new(
            Status::InvalidArg,
            format!("dimension {dim} out of range for rank {rank}"),
        ));
    }
    Ok(d as usize)
}

pub(super) fn parse_activation(name: &str, alpha: f32) -> Result<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "gelu_exact" => Ok(ActivationOp::GeluExact),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        "leaky_relu" => Ok(ActivationOp::LeakyRelu(alpha)),
        "elu" => Ok(ActivationOp::Elu(alpha)),
        "selu" => Ok(ActivationOp::Selu),
        "celu" => Ok(ActivationOp::Celu(alpha)),
        other => Err(Error::from_reason(format!("unknown activation '{other}'"))),
    }
}

pub(super) fn parse_unary(name: &str, p1: f32, p2: f32) -> Result<UnaryMathOp> {
    match name.to_ascii_lowercase().as_str() {
        "exp" => Ok(UnaryMathOp::Exp),
        "log" => Ok(UnaryMathOp::Log),
        "sqrt" => Ok(UnaryMathOp::Sqrt),
        "rsqrt" => Ok(UnaryMathOp::Rsqrt),
        "abs" => Ok(UnaryMathOp::Abs),
        "neg" => Ok(UnaryMathOp::Neg),
        "sin" => Ok(UnaryMathOp::Sin),
        "cos" => Ok(UnaryMathOp::Cos),
        "pow" => Ok(UnaryMathOp::PowScalar(p1)),
        "clamp" => Ok(UnaryMathOp::Clamp(p1, p2)),
        other => Err(Error::from_reason(format!("unknown unary op '{other}'"))),
    }
}

pub(super) fn parse_binary_broadcast(op: &str) -> Result<BinaryBroadcastOp> {
    match op.to_ascii_lowercase().as_str() {
        "add" => Ok(BinaryBroadcastOp::Add),
        "sub" => Ok(BinaryBroadcastOp::Sub),
        "mul" => Ok(BinaryBroadcastOp::Mul),
        "div" => Ok(BinaryBroadcastOp::Div),
        "max" => Ok(BinaryBroadcastOp::Max),
        "min" => Ok(BinaryBroadcastOp::Min),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown binary op '{other}'"),
        )),
    }
}

pub(super) fn parse_cmp_op(op: &str) -> Result<CmpOp> {
    match op.to_ascii_lowercase().as_str() {
        "eq" => Ok(CmpOp::Eq),
        "ne" => Ok(CmpOp::Ne),
        "lt" => Ok(CmpOp::Lt),
        "le" => Ok(CmpOp::Le),
        "gt" => Ok(CmpOp::Gt),
        "ge" => Ok(CmpOp::Ge),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown cmp op '{other}'"),
        )),
    }
}

pub(super) fn parse_interpolate_mode(mode: &str) -> Result<InterpolateMode> {
    match mode.to_ascii_lowercase().as_str() {
        "nearest" => Ok(InterpolateMode::Nearest),
        "bilinear" => Ok(InterpolateMode::Bilinear),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown InterpolateMode '{other}'"),
        )),
    }
}

pub(super) fn parse_pad_mode(mode: &str) -> Result<PadMode> {
    match mode.to_ascii_lowercase().as_str() {
        "zero" | "constant" => Ok(PadMode::Zero),
        "reflect" | "reflection" => Ok(PadMode::Reflection),
        "replicate" | "replication" => Ok(PadMode::Replication),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown PadMode '{other}'"),
        )),
    }
}

pub(super) fn parse_loss_reduction(name: &str) -> Result<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown LossReduction '{other}'"),
        )),
    }
}

pub(super) fn parse_surrogate_grad(name: &str) -> Result<SurrogateGradKind> {
    match name.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => Ok(SurrogateGradKind::FastSigmoid),
        "atan" => Ok(SurrogateGradKind::Atan),
        "superspike" | "super_spike" => Ok(SurrogateGradKind::SuperSpike),
        "triangular" => Ok(SurrogateGradKind::Triangular),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown SurrogateGradKind '{other}'"),
        )),
    }
}

pub(super) fn parse_reset_mode(name: &str) -> Result<SpikeResetMode> {
    match name.to_ascii_lowercase().as_str() {
        "soft" | "subtract" | "subtract_soft" => Ok(SpikeResetMode::SubtractSoft),
        "hard" | "zero" | "zero_hard" => Ok(SpikeResetMode::ZeroHard),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown SpikeResetMode '{other}'"),
        )),
    }
}

pub(super) fn parse_kv_cache_mode(name: &str) -> Result<KvCacheStorageMode> {
    match name.to_ascii_lowercase().as_str() {
        "f32" => Ok(KvCacheStorageMode::F32),
        "int8" | "int8_per_token" => Ok(KvCacheStorageMode::Int8PerToken),
        "fp8" | "fp8_e4m3_per_token" => Ok(KvCacheStorageMode::Fp8E4M3PerToken),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown KvCacheStorageMode '{other}'"),
        )),
    }
}

pub(super) fn parse_aelif_preset(name: &str) -> Result<AelifParams> {
    match name.to_ascii_lowercase().as_str() {
        "adapting" | "rs" | "default" => Ok(AelifParams::adapting()),
        "bursting" => Ok(AelifParams::bursting()),
        "tonic" => Ok(AelifParams::tonic()),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown AELIF preset '{other}'"),
        )),
    }
}

pub(super) fn parse_usize2(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-2 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

pub(super) fn parse_usize3(v: &[u32], name: &str) -> Result<[usize; 3]> {
    if v.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-3 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize])
}

pub(super) fn parse_usize4(v: &[u32], name: &str) -> Result<[usize; 4]> {
    if v.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-4 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
}

pub(super) fn parse_coords4(coords: Vec<Vec<i32>>) -> Result<Vec<[i32; 4]>> {
    let mut out = Vec::with_capacity(coords.len());
    for (i, c) in coords.into_iter().enumerate() {
        if c.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("coords[{i}] must have length 4, got {}", c.len()),
            ));
        }
        out.push([c[0], c[1], c[2], c[3]]);
    }
    Ok(out)
}
