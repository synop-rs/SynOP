use synop_compute::{
    AelifParams, ComputeResult, DenseTensor, HashGridConfig, SurrogateGradKind, VoxelRulebook,
    aelif_step, conv3d, conv_transpose2d, ctc_loss_fwd_bwd, deform_conv2d, e3_cg_tp,
    gaussian_splat_rasterize_fwd, gcn_aggregate, hash_grid_encode_fwd, lif_step,
    nerf_volume_render_fwd, rnnt_loss_fwd_bwd, sparse_conv3d_rulebook, spectral_conv1d,
    spectral_conv2d_fwd, ssm_scan, triplet_margin_loss_fwd_bwd,
};

use super::Tape;
use super::grad_store::{NodeId, OpRecord, TapeNode, TrackedTensor};

impl Tape {
    pub fn gcn_aggregate(
        &mut self,
        x: &TrackedTensor,
        edge_src: &DenseTensor,
        edge_dst: &DenseTensor,
        edge_weight: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = gcn_aggregate(&self.ctx, &x.data, edge_src, edge_dst, edge_weight)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::GcnAggregate {
                x: x.id,
                edge_src: edge_src.clone(),
                edge_dst: edge_dst.clone(),
                edge_weight: edge_weight.clone(),
            },
        ))
    }

    /// Pure-functional LIF Spiking Neuron step with exact multi-output BPTT surrogate adjoint.
    /// Returns `(spikes, v_next)`.
    pub fn lif_step(
        &mut self,
        x: &TrackedTensor,
        v_prev: &TrackedTensor,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        let (spikes, v_next, v_pre) = lif_step(&self.ctx, &x.data, &v_prev.data, beta, threshold)?;
        let req = x.requires_grad || v_prev.requires_grad;
        let v_next_id = NodeId(self.nodes.len() + 1);
        let spikes_t = self.push(
            spikes,
            req,
            OpRecord::LifSpikes {
                x: x.id,
                v_prev: v_prev.id,
                v_pre,
                v_next_id,
                beta,
                threshold,
                surrogate_alpha,
            },
        );
        let v_next_t = self.push(v_next, req, OpRecord::LifVNext);
        debug_assert_eq!(v_next_t.id, v_next_id);
        Ok((spikes_t, v_next_t))
    }

    /// Pure-functional AELIF (AdEx) Spiking Neuron step with exact coupled 2D `(V, w)` BPTT adjoint.
    /// Returns `(spikes, v_next, w_next)`.
    pub fn aelif_step(
        &mut self,
        current: &TrackedTensor,
        v_prev: &TrackedTensor,
        w_prev: &TrackedTensor,
        params: AelifParams,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor, TrackedTensor)> {
        let (spikes, v_next, w_next, v_pre) =
            aelif_step(&self.ctx, &current.data, &v_prev.data, &w_prev.data, params)?;
        let req = current.requires_grad || v_prev.requires_grad || w_prev.requires_grad;
        let v_next_id = NodeId(self.nodes.len() + 1);
        let w_next_id = NodeId(self.nodes.len() + 2);
        let spikes_t = self.push(
            spikes,
            req,
            OpRecord::AelifSpikes {
                current: current.id,
                v_prev: v_prev.id,
                w_prev: w_prev.id,
                v_prev_val: v_prev.data.clone(),
                v_pre,
                v_next_id,
                w_next_id,
                params,
                surrogate,
                surrogate_alpha,
            },
        );
        let v_next_t = self.push(v_next, req, OpRecord::AelifStateOut);
        let w_next_t = self.push(w_next, req, OpRecord::AelifStateOut);
        debug_assert_eq!(v_next_t.id, v_next_id);
        debug_assert_eq!(w_next_t.id, w_next_id);
        Ok((spikes_t, v_next_t, w_next_t))
    }

    /// Differentiable 2D FNO Spectral Convolution (`[B, C_in, H, W] -> [B, C_out, H, W]`)
    /// with exact Wirtinger backward into `(x, weight_re, weight_im)`.
    pub fn spectral_conv2d(
        &mut self,
        x: &TrackedTensor,
        weight_re: &TrackedTensor,
        weight_im: &TrackedTensor,
        modes_h: usize,
        modes_w: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = spectral_conv2d_fwd(
            &self.ctx,
            &x.data,
            &weight_re.data,
            &weight_im.data,
            modes_h,
            modes_w,
        )?;
        let req = x.requires_grad || weight_re.requires_grad || weight_im.requires_grad;
        let op = if req {
            OpRecord::SpectralConv2d {
                x: x.id,
                w_re: weight_re.id,
                w_im: weight_im.id,
                x_val: x.data.clone(),
                w_re_val: weight_re.data.clone(),
                w_im_val: weight_im.data.clone(),
                modes_h,
                modes_w,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Differentiable Warp-RNNT 2D log-semiring loss returning `(loss_f32, loss_node_id)`
    /// compatible with [`Tape::backward_from_loss`].
    pub fn rnnt_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &[i32],
        logit_lens: &[i32],
        target_lens: &[i32],
        blank_id: i32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) =
            rnnt_loss_fwd_bwd(&self.ctx, &logits.data, targets, logit_lens, target_lens, blank_id)?;
        let loss_t = DenseTensor::from_f32_slice(&self.ctx, &[1], &[loss])?;
        let node = self.push(
            loss_t,
            logits.requires_grad,
            OpRecord::CrossEntropy {
                logits: logits.id,
                dlogits,
            },
        );
        Ok((loss, node.id))
    }

    /// Differentiable Instant-NGP Multi-Resolution HashGrid trilinear encoding with scatter-add backward into `table`.
    pub fn hash_grid_encode(
        &mut self,
        coords: &DenseTensor,
        table: &TrackedTensor,
        cfg: HashGridConfig,
    ) -> ComputeResult<TrackedTensor> {
        let out = hash_grid_encode_fwd(&self.ctx, coords, &table.data, cfg)?;
        let op = if table.requires_grad {
            OpRecord::HashGridEncode {
                table: table.id,
                coords_val: coords.clone(),
                cfg,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, table.requires_grad, op))
    }

    /// Differentiable 3D Gaussian Splatting rasterizer returning `(rgb [H,W,3], transmittance [H,W])`
    /// with analytical backward into `(means2d, conics, colors, opacities)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_splat_rasterize(
        &mut self,
        means2d: &TrackedTensor,
        conics: &TrackedTensor,
        colors: &TrackedTensor,
        opacities: &TrackedTensor,
        bg_rgb: [f32; 3],
        height: usize,
        width: usize,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (img, trans) = gaussian_splat_rasterize_fwd(
            &self.ctx,
            &means2d.data,
            &conics.data,
            &colors.data,
            &opacities.data,
            bg_rgb,
            height,
            width,
        )?;
        let req = means2d.requires_grad
            || conics.requires_grad
            || colors.requires_grad
            || opacities.requires_grad;
        let op = if req {
            OpRecord::GaussianSplatRasterize {
                means2d: means2d.id,
                conics: conics.id,
                colors: colors.id,
                opacities: opacities.id,
                means2d_val: means2d.data.clone(),
                conics_val: conics.data.clone(),
                colors_val: colors.data.clone(),
                opacities_val: opacities.data.clone(),
                bg_rgb,
                height,
                width,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(img, req, op), trans))
    }

    /// Differentiable NeRF volumetric emission-absorption quadrature returning
    /// `(rgb_tracked [N_rays, 3], depth [N_rays], acc_opacity [N_rays])`.
    #[allow(clippy::too_many_arguments)]
    pub fn nerf_volume_render(
        &mut self,
        sigmas: &TrackedTensor,
        rgbs: &TrackedTensor,
        deltas: &[f32],
        z_vals: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(TrackedTensor, DenseTensor, DenseTensor)> {
        let sig_h = sigmas.data.to_vec::<f32>(&self.ctx)?;
        let rgb_h = rgbs.data.to_vec::<f32>(&self.ctx)?;
        let (rgb_out, depth_out, acc_out, _) =
            nerf_volume_render_fwd(&sig_h, &rgb_h, deltas, z_vals, n_rays, n_samples, bg_rgb);
        let rgb_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64, 3], &rgb_out)?;
        let depth_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64], &depth_out)?;
        let acc_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64], &acc_out)?;
        let req = sigmas.requires_grad || rgbs.requires_grad;
        let op = if req {
            OpRecord::NerfVolumeRender {
                sigmas: sigmas.id,
                rgbs: rgbs.id,
                sigmas_val: sigmas.data.clone(),
                rgbs_val: rgbs.data.clone(),
                deltas: deltas.to_vec(),
                n_rays,
                n_samples,
                bg_rgb,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(rgb_t, req, op), depth_t, acc_t))
    }

    pub fn conv3d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv3d(&self.ctx, &x.data, &w.data, bias.map(|b| &b.data), stride, padding)?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv3d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn conv_transpose2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv_transpose2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::ConvTranspose2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        offset: &TrackedTensor,
        mask: &TrackedTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = deform_conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            &offset.data,
            &mask.data,
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || offset.requires_grad || mask.requires_grad;
        let op = if req {
            OpRecord::DeformConv2d {
                x: x.id,
                w: w.id,
                offset: offset.id,
                mask: mask.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                offset_val: offset.data.clone(),
                mask_val: mask.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn spectral_conv1d(
        &mut self,
        x: &TrackedTensor,
        w_real: &TrackedTensor,
        w_imag: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = spectral_conv1d(&self.ctx, &x.data, &w_real.data, &w_imag.data)?;
        let req = x.requires_grad || w_real.requires_grad || w_imag.requires_grad;
        let op = if req {
            OpRecord::SpectralConv1d {
                x: x.id,
                w_real: w_real.id,
                w_imag: w_imag.id,
                x_val: x.data.clone(),
                wr_val: w_real.data.clone(),
                wi_val: w_imag.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ssm_scan(
        &mut self,
        x: &TrackedTensor,
        a: &TrackedTensor,
        b_in: &TrackedTensor,
        c_out: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let (out, h_states) = ssm_scan(&self.ctx, &x.data, &a.data, &b_in.data, &c_out.data)?;
        let req = x.requires_grad || a.requires_grad || b_in.requires_grad || c_out.requires_grad;
        let op = if req {
            OpRecord::SsmScan {
                x: x.id,
                a: a.id,
                b_in: b_in.id,
                c_out: c_out.id,
                x_val: x.data.clone(),
                a_val: a.data.clone(),
                b_val: b_in.data.clone(),
                c_val: c_out.data.clone(),
                h_states,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ctc_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &[Vec<u32>],
        blank: u32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = ctc_loss_fwd_bwd(&self.ctx, &logits.data, targets, blank)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    pub fn triplet_margin_loss(
        &mut self,
        anchor: &TrackedTensor,
        positive: &TrackedTensor,
        negative: &TrackedTensor,
        margin: f32,
        eps: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, da, dp, dn) = triplet_margin_loss_fwd_bwd(
            &self.ctx,
            &anchor.data,
            &positive.data,
            &negative.data,
            margin,
            eps,
        )?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: anchor.requires_grad || positive.requires_grad || negative.requires_grad,
            op: OpRecord::TripletLoss {
                a: anchor.id,
                p: positive.id,
                n: negative.id,
                da,
                dp,
                dn,
            },
        });
        Ok((loss, id))
    }

    pub fn e3_cg_tp(
        &mut self,
        x: &TrackedTensor,
        y_sh: &TrackedTensor,
        w: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = e3_cg_tp(&self.ctx, &x.data, &y_sh.data, &w.data)?;
        let req = x.requires_grad || y_sh.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::E3CgTp {
                x: x.id,
                y_sh: y_sh.id,
                w: w.id,
                x_val: x.data.clone(),
                y_sh_val: y_sh.data.clone(),
                w_val: w.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sparse_conv3d(
        &mut self,
        feats: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        rulebook: &VoxelRulebook,
    ) -> ComputeResult<TrackedTensor> {
        let out = sparse_conv3d_rulebook(
            &self.ctx,
            &feats.data,
            &w.data,
            bias.map(|b| &b.data),
            rulebook,
        )?;
        let req = feats.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::SparseConv3d {
                feats: feats.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                feats_val: feats.data.clone(),
                w_val: w.data.clone(),
                rulebook: Box::new(rulebook.clone()),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }
}
