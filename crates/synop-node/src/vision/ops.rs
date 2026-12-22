use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_vision::{
    box_iou_matrix as rust_box_iou_matrix,
    box_iou_matrix_tensor as rust_box_iou_matrix_tensor,
    cyclic_shift_2d as rust_cyclic_shift_2d,
    cyclic_shift_2d_tensor as rust_cyclic_shift_2d_tensor,
    flip_nchw_tensor as rust_flip_nchw_tensor,
    giou_loss_boxes as rust_giou_loss_boxes,
    grid_sample_2d as rust_grid_sample_2d,
    nms_2d as rust_nms_2d,
    normalize_nchw_tensor as rust_normalize_nchw_tensor,
    roi_align_2d as rust_roi_align_2d,
    window_partition_2d as rust_window_partition_2d,
    window_partition_2d_tensor as rust_window_partition_2d_tensor,
    window_reverse_2d as rust_window_reverse_2d,
    window_reverse_2d_tensor as rust_window_reverse_2d_tensor,
    GridPaddingMode,
    PadMode,
    VisionTransforms,
};
use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_pad_mode(name: &str) -> Result<GridPaddingMode> {
    match name.to_ascii_lowercase().as_str() {
        "zeros" => Ok(GridPaddingMode::Zeros),
        "border" => Ok(GridPaddingMode::Border),
        "reflection" => Ok(GridPaddingMode::Reflection),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown padding_mode '{other}'"),
        )),
    }
}

pub(super) fn parse_transform_pad_mode(name: &str, fill: f32) -> Result<PadMode> {
    match name.to_ascii_lowercase().as_str() {
        "constant" => Ok(PadMode::Constant(fill)),
        "reflect" => Ok(PadMode::Reflect),
        "edge" | "replicate" => Ok(PadMode::Edge),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown pad mode '{other}'"),
        )),
    }
}

fn parse_boxes(flat: Vec<Vec<f64>>) -> Result<Vec<[f32; 4]>> {
    let mut out = Vec::with_capacity(flat.len());
    for b in flat {
        if b.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                "each box must have 4 coordinates [x1, y1, x2, y2]",
            ));
        }
        out.push([b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32]);
    }
    Ok(out)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn vision_roi_align_2d(
    feat: &NativeTensor,
    rois: &NativeTensor,
    pooled_h: u32,
    pooled_w: u32,
    spatial_scale: Option<f64>,
    sampling_ratio: Option<i32>,
    aligned: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_roi_align_2d(
        &ctx,
        feat.tensor_ref()?,
        rois.tensor_ref()?,
        pooled_h as usize,
        pooled_w as usize,
        spatial_scale.unwrap_or(1.0) as f32,
        sampling_ratio.unwrap_or(-1),
        aligned.unwrap_or(true),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_grid_sample_2d(
    input: &NativeTensor,
    grid: &NativeTensor,
    nearest: Option<bool>,
    padding_mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pm = parse_pad_mode(padding_mode.as_deref().unwrap_or("zeros"))?;
    let out = rust_grid_sample_2d(
        &ctx,
        input.tensor_ref()?,
        grid.tensor_ref()?,
        nearest.unwrap_or(false),
        pm,
        align_corners.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_box_iou_matrix(boxes1: Vec<Vec<f64>>, boxes2: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let b1 = parse_boxes(boxes1)?;
    let b2 = parse_boxes(boxes2)?;
    Ok(rust_box_iou_matrix(&b1, &b2)
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as f64).collect())
        .collect())
}

#[napi]
pub fn vision_nms_2d(
    boxes: Vec<Vec<f64>>,
    scores: Float32Array,
    iou_threshold: f64,
) -> Result<Vec<u32>> {
    let b = parse_boxes(boxes)?;
    if b.len() != scores.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "boxes and scores length mismatch",
        ));
    }
    Ok(rust_nms_2d(&b, scores.as_ref(), iou_threshold as f32)
        .into_iter()
        .map(|i| i as u32)
        .collect())
}

#[napi]
pub fn vision_giou_loss_boxes(pred: Vec<Vec<f64>>, target: Vec<Vec<f64>>) -> Result<f64> {
    let p = parse_boxes(pred)?;
    let t = parse_boxes(target)?;
    if p.len() != t.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "pred and target length mismatch",
        ));
    }
    Ok(rust_giou_loss_boxes(&p, &t) as f64)
}

#[napi]
pub fn vision_window_partition_2d(x: &NativeTensor, window_size: u32) -> Result<NativeTensor> {
    let xr = x.tensor_ref()?;
    if xr.rank() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            "window_partition_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let d = xr.dims();
    let ctx = cpu_ctx()?;
    let out = rust_window_partition_2d_tensor(&ctx, xr, d[0], d[1], d[2], d[3], window_size as usize)
        .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_window_reverse_2d(
    windows: &NativeTensor,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_window_reverse_2d_tensor(
        &ctx,
        windows.tensor_ref()?,
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_cyclic_shift_2d(
    x: &NativeTensor,
    shift_h: i32,
    shift_w: i32,
) -> Result<NativeTensor> {
    let xr = x.tensor_ref()?;
    if xr.rank() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            "cyclic_shift_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let d = xr.dims();
    let ctx = cpu_ctx()?;
    let out = rust_cyclic_shift_2d_tensor(
        &ctx,
        xr,
        d[0],
        d[1],
        d[2],
        d[3],
        shift_h as isize,
        shift_w as isize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_flip_nchw(x: &NativeTensor, vertical: Option<bool>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_flip_nchw_tensor(&ctx, x.tensor_ref()?, vertical.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_normalize_nchw(
    x: &NativeTensor,
    mean: Float32Array,
    std: Float32Array,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_normalize_nchw_tensor(&ctx, x.tensor_ref()?, mean.as_ref(), std.as_ref())
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_center_crop_nchw(x: &NativeTensor, out_h: u32, out_w: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        VisionTransforms::center_crop_nchw(&ctx, x.tensor_ref()?, out_h as usize, out_w as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_box_iou_matrix_tensor(
    boxes1: &NativeTensor,
    boxes2: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_box_iou_matrix_tensor(&ctx, boxes1.tensor_ref()?, boxes2.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_cyclic_shift_2d_tensor(
    x: &NativeTensor,
    shift_h: i32,
    shift_w: i32,
) -> Result<NativeTensor> {
    vision_cyclic_shift_2d(x, shift_h, shift_w)
}

#[napi]
pub fn vision_cyclic_shift_2d_flat(
    x: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    shift_h: i32,
    shift_w: i32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if x.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "cyclic_shift_2d_flat: expected {} elements, got {}",
                expected,
                x.len()
            ),
        ));
    }
    Ok(Float32Array::new(rust_cyclic_shift_2d(
        x.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        shift_h as isize,
        shift_w as isize,
    )))
}

#[napi]
pub fn vision_window_partition_2d_tensor(
    x: &NativeTensor,
    window_size: u32,
) -> Result<NativeTensor> {
    vision_window_partition_2d(x, window_size)
}

#[napi]
pub fn vision_window_partition_2d_flat(
    x: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if x.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "window_partition_2d_flat: expected {} elements, got {}",
                expected,
                x.len()
            ),
        ));
    }
    let out = rust_window_partition_2d(
        x.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn vision_window_reverse_2d_tensor(
    windows: &NativeTensor,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<NativeTensor> {
    vision_window_reverse_2d(windows, batch, height, width, channels, window_size)
}

#[napi]
pub fn vision_window_reverse_2d_flat(
    windows: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if windows.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "window_reverse_2d_flat: expected {} elements, got {}",
                expected,
                windows.len()
            ),
        ));
    }
    let out = rust_window_reverse_2d(
        windows.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn vision_flip_nchw_tensor(x: &NativeTensor, vertical: Option<bool>) -> Result<NativeTensor> {
    vision_flip_nchw(x, vertical)
}

#[napi]
pub fn vision_normalize_nchw_tensor(
    x: &NativeTensor,
    mean: Float32Array,
    std: Float32Array,
) -> Result<NativeTensor> {
    vision_normalize_nchw(x, mean, std)
}
