use synop_compute::{
    ComputeError, ComputeResult, DenseTensor, binary_broadcast_bwd, conv3d_bwd,
    conv_transpose2d_bwd, cumsum_dim, deform_conv2d_bwd, e3_cg_tp_bwd, gather_dim,
    gaussian_splat_rasterize_bwd, geglu_bwd, grouped_dropout, hash_grid_encode_bwd,
    index_select_bwd, interpolate_2d_bwd, log_softmax_bwd, logsumexp_dim_bwd, masked_fill,
    max_min_dim_bwd, msa2_shared_kv_sparse_attn_bwd, nerf_volume_render_bwd, pad_2d_bwd,
    permute_nd, prelu_bwd, scatter_add_dim, slice_dim, slice_dim_bwd,
    sparse_conv3d_rulebook_bwd, spectral_conv1d_bwd, spectral_conv2d_bwd, ssm_scan_bwd,
    sum_mean_dim_bwd, tril_triu, unary_math_bwd, var_dim_bwd, where_select_bwd,
};

use super::Tape;
use super::grad_store::{GradStore, OpRecord, tensor_dims_i64};

impl Tape {
    pub(super) fn sweep_op_extended(
        &self,
        op: &OpRecord,
        dy: DenseTensor,
        store: &mut GradStore,
    ) -> ComputeResult<()> {
        match op {
            OpRecord::Conv3d {
                x,
                w,
                bias,
                x_val,
                w_val,
                stride,
                padding,
            } => {
                let (dx, dw, db) =
                    conv3d_bwd(&self.ctx, &dy, x_val, w_val, bias.is_some(), *stride, *padding)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
                if let (Some(bid), Some(db_t)) = (bias, db) {
                    if self.nodes[bid.0].requires_grad {
                        store.accumulate(&self.ctx, *bid, db_t)?;
                    }
                }
            }
            OpRecord::ConvTranspose2d {
                x,
                w,
                bias,
                x_val,
                w_val,
                stride,
                padding,
            } => {
                let (dx, dw, db) = conv_transpose2d_bwd(
                    &self.ctx,
                    &dy,
                    x_val,
                    w_val,
                    bias.is_some(),
                    *stride,
                    *padding,
                )?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
                if let (Some(bid), Some(db_t)) = (bias, db) {
                    if self.nodes[bid.0].requires_grad {
                        store.accumulate(&self.ctx, *bid, db_t)?;
                    }
                }
            }
            OpRecord::DeformConv2d {
                x,
                w,
                offset,
                mask,
                x_val,
                w_val,
                offset_val,
                mask_val,
                stride,
                padding,
            } => {
                let (dx, dw, doff, dm) = deform_conv2d_bwd(
                    &self.ctx,
                    &dy,
                    x_val,
                    w_val,
                    offset_val,
                    mask_val,
                    *stride,
                    *padding,
                )?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
                if self.nodes[offset.0].requires_grad {
                    store.accumulate(&self.ctx, *offset, doff)?;
                }
                if self.nodes[mask.0].requires_grad {
                    store.accumulate(&self.ctx, *mask, dm)?;
                }
            }
            OpRecord::SpectralConv1d {
                x,
                w_real,
                w_imag,
                x_val,
                wr_val,
                wi_val,
            } => {
                let (dx, dwr, dwi) =
                    spectral_conv1d_bwd(&self.ctx, &dy, x_val, wr_val, wi_val)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w_real.0].requires_grad {
                    store.accumulate(&self.ctx, *w_real, dwr)?;
                }
                if self.nodes[w_imag.0].requires_grad {
                    store.accumulate(&self.ctx, *w_imag, dwi)?;
                }
            }
            OpRecord::SsmScan {
                x,
                a,
                b_in,
                c_out,
                x_val,
                a_val,
                b_val,
                c_val,
                h_states,
            } => {
                let (dx, da, db, dc) =
                    ssm_scan_bwd(&self.ctx, &dy, x_val, a_val, b_val, c_val, h_states)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[a.0].requires_grad {
                    store.accumulate(&self.ctx, *a, da)?;
                }
                if self.nodes[b_in.0].requires_grad {
                    store.accumulate(&self.ctx, *b_in, db)?;
                }
                if self.nodes[c_out.0].requires_grad {
                    store.accumulate(&self.ctx, *c_out, dc)?;
                }
            }
            OpRecord::E3CgTp {
                x,
                y_sh,
                w,
                x_val,
                y_sh_val,
                w_val,
            } => {
                let (dx, dysh, dw) = e3_cg_tp_bwd(&self.ctx, &dy, x_val, y_sh_val, w_val)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[y_sh.0].requires_grad {
                    store.accumulate(&self.ctx, *y_sh, dysh)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
            }
            OpRecord::SparseConv3d {
                feats,
                w,
                bias,
                feats_val,
                w_val,
                rulebook,
            } => {
                let (df, dw, db) = sparse_conv3d_rulebook_bwd(
                    &self.ctx,
                    &dy,
                    feats_val,
                    w_val,
                    bias.is_some(),
                    rulebook,
                )?;
                if self.nodes[feats.0].requires_grad {
                    store.accumulate(&self.ctx, *feats, df)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
                if let (Some(bid), Some(db_t)) = (bias, db) {
                    if self.nodes[bid.0].requires_grad {
                        store.accumulate(&self.ctx, *bid, db_t)?;
                    }
                }
            }
            OpRecord::BinaryBroadcast { a, b, a_val, b_val, op } => {
                let (da, db) = binary_broadcast_bwd(&self.ctx, &dy, a_val, b_val, *op)?;
                if self.nodes[a.0].requires_grad {
                    store.accumulate(&self.ctx, *a, da)?;
                }
                if self.nodes[b.0].requires_grad {
                    store.accumulate(&self.ctx, *b, db)?;
                }
            }
            OpRecord::UnaryMath { x, x_val, op } => {
                if self.nodes[x.0].requires_grad {
                    let dx = unary_math_bwd(&self.ctx, &dy, x_val, *op)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::WhereSelect { x, y, mask } => {
                let (dx, dy_in) = where_select_bwd(&self.ctx, &dy, mask)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[y.0].requires_grad {
                    store.accumulate(&self.ctx, *y, dy_in)?;
                }
            }
            OpRecord::MaskedFill { x, mask } => {
                if self.nodes[x.0].requires_grad {
                    let dx = masked_fill(&self.ctx, &dy, mask, 0.0)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::TrilTriu { x, diagonal, upper } => {
                if self.nodes[x.0].requires_grad {
                    let dx = tril_triu(&self.ctx, &dy, *diagonal, *upper)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::SumMeanDim { x, in_dims, dim, is_mean } => {
                if self.nodes[x.0].requires_grad {
                    let dx = sum_mean_dim_bwd(&self.ctx, &dy, in_dims, *dim, *is_mean)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::MaxMinDim { x, in_dims, dim, indices } => {
                if self.nodes[x.0].requires_grad {
                    let dx = max_min_dim_bwd(&self.ctx, &dy, indices, in_dims, *dim)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::VarDim { x, x_val, dim, unbiased } => {
                if self.nodes[x.0].requires_grad {
                    let dx = var_dim_bwd(&self.ctx, &dy, x_val, *dim, *unbiased)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::LogSumExpDim { x, x_val, lse_val, dim } => {
                if self.nodes[x.0].requires_grad {
                    let dx = logsumexp_dim_bwd(&self.ctx, &dy, x_val, lse_val, *dim)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::CumSumDim { x, dim } => {
                if self.nodes[x.0].requires_grad {
                    let dx = cumsum_dim(&self.ctx, &dy, *dim, true)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::TopKDim { x, in_dims, dim, indices } => {
                if self.nodes[x.0].requires_grad {
                    let dx = scatter_add_dim(&self.ctx, in_dims, *dim, indices, &dy)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::PermuteNd { x, inv_perm } => {
                if self.nodes[x.0].requires_grad {
                    let dx = permute_nd(&self.ctx, &dy, inv_perm)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::CatDim { inputs, dim } => {
                let mut off = 0usize;
                for &(nid, len) in inputs {
                    if self.nodes[nid.0].requires_grad {
                        let part = slice_dim(&self.ctx, &dy, *dim, off, off + len)?;
                        store.accumulate(&self.ctx, nid, part)?;
                    }
                    off += len;
                }
            }
            OpRecord::StackDim { inputs, orig_dims, dim } => {
                for (i, &nid) in inputs.iter().enumerate() {
                    if self.nodes[nid.0].requires_grad {
                        let part = slice_dim(&self.ctx, &dy, *dim, i, i + 1)?.reshape(orig_dims)?;
                        store.accumulate(&self.ctx, nid, part)?;
                    }
                }
            }
            OpRecord::SliceDim { x, in_dims, dim, start, end } => {
                if self.nodes[x.0].requires_grad {
                    let dx = slice_dim_bwd(&self.ctx, &dy, in_dims, *dim, *start, *end)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::GatherDim { x, in_dims, dim, indices } => {
                if self.nodes[x.0].requires_grad {
                    let dx = scatter_add_dim(&self.ctx, in_dims, *dim, indices, &dy)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::ScatterAddDim { src, dim, indices } => {
                if self.nodes[src.0].requires_grad {
                    let dsrc = gather_dim(&self.ctx, &dy, *dim, indices)?;
                    store.accumulate(&self.ctx, *src, dsrc)?;
                }
            }
            OpRecord::IndexSelect { x, in_dims, dim, indices } => {
                if self.nodes[x.0].requires_grad {
                    let dx = index_select_bwd(&self.ctx, &dy, indices, in_dims, *dim)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::PReLU { x, w, x_val, w_val } => {
                let (dx, dw) = prelu_bwd(&self.ctx, &dy, x_val, w_val)?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w.0].requires_grad {
                    store.accumulate(&self.ctx, *w, dw)?;
                }
            }
            OpRecord::LogSoftmax { x, y_val } => {
                if self.nodes[x.0].requires_grad {
                    let dx = log_softmax_bwd(&self.ctx, &dy, y_val)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::GeGlu { gate, up, gate_val, up_val } => {
                let (dg, du) = geglu_bwd(&self.ctx, &dy, gate_val, up_val)?;
                if self.nodes[gate.0].requires_grad {
                    store.accumulate(&self.ctx, *gate, dg)?;
                }
                if self.nodes[up.0].requires_grad {
                    store.accumulate(&self.ctx, *up, du)?;
                }
            }
            OpRecord::Interpolate2d { x, in_dims, mode, align_corners } => {
                if self.nodes[x.0].requires_grad {
                    let dx = interpolate_2d_bwd(&self.ctx, &dy, in_dims, *mode, *align_corners)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::Pad2d { x, in_dims, pad, mode } => {
                if self.nodes[x.0].requires_grad {
                    let dx = pad_2d_bwd(&self.ctx, &dy, in_dims, *pad, *mode)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::GroupedDropout { x, group_size, p, seed } => {
                if self.nodes[x.0].requires_grad {
                    let dx = grouped_dropout(&self.ctx, &dy, *group_size, *p, *seed)?;
                    store.accumulate(&self.ctx, *x, dx)?;
                }
            }
            OpRecord::Msa2SparseAttn {
                q,
                kv_shared,
                q_val,
                kv_val,
                o_val,
                lse_val,
                topk_blocks,
                d_r,
                block_tokens,
            } => {
                let (dq, dkv) = msa2_shared_kv_sparse_attn_bwd(
                    &self.ctx,
                    q_val,
                    kv_val,
                    o_val,
                    lse_val,
                    &dy,
                    topk_blocks,
                    *d_r,
                    *block_tokens,
                )?;
                if self.nodes[q.0].requires_grad {
                    store.accumulate(&self.ctx, *q, dq)?;
                }
                if self.nodes[kv_shared.0].requires_grad {
                    store.accumulate(&self.ctx, *kv_shared, dkv)?;
                }
            }
            OpRecord::SpectralConv2d {
                x,
                w_re,
                w_im,
                x_val,
                w_re_val,
                w_im_val,
                modes_h,
                modes_w,
            } => {
                let (dx, dwr, dwi) = spectral_conv2d_bwd(
                    &self.ctx,
                    &dy,
                    x_val,
                    w_re_val,
                    w_im_val,
                    *modes_h,
                    *modes_w,
                )?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[w_re.0].requires_grad {
                    store.accumulate(&self.ctx, *w_re, dwr)?;
                }
                if self.nodes[w_im.0].requires_grad {
                    store.accumulate(&self.ctx, *w_im, dwi)?;
                }
            }
            OpRecord::HashGridEncode {
                table,
                coords_val,
                cfg,
            } => {
                if self.nodes[table.0].requires_grad {
                    let dtab = hash_grid_encode_bwd(&self.ctx, coords_val, &dy, *cfg)?;
                    store.accumulate(&self.ctx, *table, dtab)?;
                }
            }
            OpRecord::GaussianSplatRasterize {
                means2d,
                conics,
                colors,
                opacities,
                means2d_val,
                conics_val,
                colors_val,
                opacities_val,
                bg_rgb,
                height,
                width,
            } => {
                let dy_h = dy.to_vec::<f32>(&self.ctx)?;
                let m2_h = means2d_val.to_vec::<f32>(&self.ctx)?;
                let cn_h = conics_val.to_vec::<f32>(&self.ctx)?;
                let col_h = colors_val.to_vec::<f32>(&self.ctx)?;
                let op_h = opacities_val.to_vec::<f32>(&self.ctx)?;
                let (dm2, dcn, dcol, dop) = gaussian_splat_rasterize_bwd(
                    &dy_h, &m2_h, &cn_h, &col_h, &op_h, *bg_rgb, *height, *width,
                );
                let n = op_h.len() as i64;
                if self.nodes[means2d.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 2], &dm2)?;
                    store.accumulate(&self.ctx, *means2d, g)?;
                }
                if self.nodes[conics.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 3], &dcn)?;
                    store.accumulate(&self.ctx, *conics, g)?;
                }
                if self.nodes[colors.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 3], &dcol)?;
                    store.accumulate(&self.ctx, *colors, g)?;
                }
                if self.nodes[opacities.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(&self.ctx, &[n], &dop)?;
                    store.accumulate(&self.ctx, *opacities, g)?;
                }
            }
            OpRecord::NerfVolumeRender {
                sigmas,
                rgbs,
                sigmas_val,
                rgbs_val,
                deltas,
                n_rays,
                n_samples,
                bg_rgb,
            } => {
                let dy_h = dy.to_vec::<f32>(&self.ctx)?;
                let sig_h = sigmas_val.to_vec::<f32>(&self.ctx)?;
                let rgb_h = rgbs_val.to_vec::<f32>(&self.ctx)?;
                let (dsig, dcol) = nerf_volume_render_bwd(
                    &dy_h, &sig_h, &rgb_h, deltas, *n_rays, *n_samples, *bg_rgb,
                );
                if self.nodes[sigmas.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(
                        &self.ctx,
                        &tensor_dims_i64(sigmas_val),
                        &dsig,
                    )?;
                    store.accumulate(&self.ctx, *sigmas, g)?;
                }
                if self.nodes[rgbs.0].requires_grad {
                    let g = DenseTensor::from_f32_slice(
                        &self.ctx,
                        &tensor_dims_i64(rgbs_val),
                        &dcol,
                    )?;
                    store.accumulate(&self.ctx, *rgbs, g)?;
                }
            }
            OpRecord::CustomVjp {
                inputs,
                input_shapes,
                vjp,
                tag: _tag,
                calculus: _,
            } => {
                Self::validate_host_f32_finite(
                    &dy,
                    "Tape::backward(CustomVjp): non-finite upstream grad_out (NaN/Inf)",
                )?;
                let input_grads = vjp(&self.ctx, &dy)?;
                if input_grads.len() != inputs.len() {
                    return Err(ComputeError::InvalidArgument(
                        "Tape::backward(CustomVjp): VJP returned mismatched input gradient count",
                    ));
                }
                for (idx, (&node_id, grad)) in inputs.iter().zip(input_grads).enumerate()
                {
                    Self::validate_host_f32_finite(
                        &grad,
                        "Tape::backward(CustomVjp): VJP returned non-finite input gradient (NaN/Inf)",
                    )?;
                    let got_shape: Vec<usize> =
                        (0..grad.rank()).map(|i| grad.dims()[i]).collect();
                    if got_shape != input_shapes[idx] {
                        return Err(ComputeError::InvalidArgument(
                            "Tape::backward(CustomVjp): VJP returned input gradient with mismatched shape",
                        ));
                    }
                    if self.nodes[node_id.0].requires_grad {
                        store.accumulate(&self.ctx, node_id, grad)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}
