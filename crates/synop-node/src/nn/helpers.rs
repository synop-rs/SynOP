use napi::bindgen_prelude::*;

use synop_compute::{SpikeResetMode, SurrogateGradKind};
use synop_nn::LinearAttentionVariant;
use synop_tensor::ScatterReduceOp;

pub(super) fn parse_usize2(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 2"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

pub(super) fn parse_usize3(v: &[u32], name: &str) -> Result<[usize; 3]> {
    if v.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 3"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize])
}

pub(super) fn parse_usize4(v: &[u32], name: &str) -> Result<[usize; 4]> {
    if v.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 4"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
}

pub(super) fn parse_surrogate(name: &str) -> Result<SurrogateGradKind> {
    match name.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => Ok(SurrogateGradKind::FastSigmoid),
        "atan" => Ok(SurrogateGradKind::Atan),
        "superspike" | "super_spike" => Ok(SurrogateGradKind::SuperSpike),
        "triangular" => Ok(SurrogateGradKind::Triangular),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown surrogate gradient '{other}'"),
        )),
    }
}

pub(super) fn parse_reset_mode(name: &str) -> Result<SpikeResetMode> {
    match name.to_ascii_lowercase().as_str() {
        "hard" | "zero" | "zero_hard" => Ok(SpikeResetMode::ZeroHard),
        "soft" | "subtract" | "subtract_soft" => Ok(SpikeResetMode::SubtractSoft),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown reset_mode '{other}'"),
        )),
    }
}

pub(super) fn parse_linear_attn_variant(name: &str) -> Result<LinearAttentionVariant> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_linear" => Ok(LinearAttentionVariant::StandardLinear),
        "retnet" => Ok(LinearAttentionVariant::RetNet),
        "gla" => Ok(LinearAttentionVariant::Gla),
        "mamba2_ssd" | "ssd" => Ok(LinearAttentionVariant::Mamba2Ssd),
        "deltanet" => Ok(LinearAttentionVariant::DeltaNet),
        "gdn" => Ok(LinearAttentionVariant::Gdn),
        "gdn2" => Ok(LinearAttentionVariant::Gdn2),
        "kda" => Ok(LinearAttentionVariant::Kda),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown linear attention variant '{other}'"),
        )),
    }
}

pub(super) fn parse_scatter_reduce(name: &str) -> Result<ScatterReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ScatterReduceOp::Sum),
        "mean" => Ok(ScatterReduceOp::Mean),
        "max" => Ok(ScatterReduceOp::Max),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown scatter reduce '{other}'"),
        )),
    }
}
