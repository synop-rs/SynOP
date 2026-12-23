//! First-class Calculus Operator Metadata, Policies, and `DifferentialTransform` on [`Tape`].
//!
//! Architectural separation:
//! - **Integration (`DefiniteIntegral`, `VariableBoundIntegral`, `OdeSolve`)** is represented as
//!   first-class calculus metadata attached to [`Tape`] boundary nodes, enabling the reverse-mode
//!   engine to inspect, audit, and dispatch exact Leibniz boundary rules, O(1)-memory Adjoint ODE
//!   backpropagation, or Fundamental Theorem of Calculus (FTC) short-circuiting.
//! - **Differentiation (`DifferentialTransform`)** acts as a graph/function transformation over a
//!   [`Tape`], inspecting calculus nodes rather than nesting tapes inside algebraic ops — preserving
//!   zero-overhead fast paths for standard neural layers.

use std::sync::Arc;

use synop_compute::{
    add, axpy_f32, mul, scale_f32, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::calculus::{quadrature_nodes_weights, QuadratureRule};
use crate::implicit::NeuralOdeAdjoint;
use crate::tape::{GradStore, NodeId, Tape, TrackedTensor};

/// First-class mathematical kind of a calculus operator recorded on a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CalculusOpKind {
    /// Fixed-bound definite integral `∫_a^b f(t; θ) dt`.
    DefiniteIntegral {
        a: f64,
        b: f64,
        rule: QuadratureRule,
        n_panels: usize,
    },
    /// Variable-bound definite integral `∫_{a(θ)}^{b(θ)} f(t; θ) dt` (Leibniz rule / FTC).
    VariableBoundIntegral {
        rule: QuadratureRule,
        n_panels: usize,
        has_var_a: bool,
        has_var_b: bool,
    },
    /// Initial-value ODE integration `dz/dt = f(z, t; θ)` from `t0` to `t1`.
    OdeSolve { t0: f64, t1: f64, steps: usize },
}

/// Execution & differentiation strategy for a calculus node on [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalculusPolicy {
    /// Apply Fundamental Theorem of Calculus short-circuit (`d/dx ∫_a^x f(t) dt -> f(x)`)
    /// whenever differentiating a variable-bound integral with respect to its bound.
    FtcShortCircuit,
    /// Differentiate under the integral sign via exact Leibniz rule:
    /// `f(b) b' - f(a) a' + ∫_a^b ∂_θ f(t; θ) dt`.
    LeibnizExact,
    /// Backpropagate ODEs via O(1)-memory augmented Adjoint ODE integration (`t1 -> t0`).
    AdjointO1,
    /// Unroll quadrature or RK4 substeps directly onto the parent tape (oracle / debug mode).
    UnrollTape,
}

/// Metadata stored inside a calculus-aware [`Tape`] node (zero overhead for non-calculus ops).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalculusMeta {
    pub kind: CalculusOpKind,
    pub policy: CalculusPolicy,
}

/// Inspection record returned by [`Tape::calculus_ops`] and [`DifferentialTransform`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalculusNodeInfo {
    pub node_id: NodeId,
    pub kind: CalculusOpKind,
    pub policy: CalculusPolicy,
    pub tag: &'static str,
}

/// Type alias for a differentiable parametric integrand `f(sub_tape, t, params) -> TrackedTensor`.
pub type TapeIntegrandFn =
    Arc<dyn Fn(&mut Tape, f64, &[TrackedTensor]) -> ComputeResult<TrackedTensor> + Send + Sync>;

/// Computes scalar inner product `sum(g_out * f_val)` as a `[1]` F32 tensor on `ctx`'s device.
fn scalar_dot_tensor(
    ctx: &ComputeContext,
    g_out: &DenseTensor,
    f_val: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let prod = mul(ctx, g_out, f_val)?;
    let vals = prod.to_f32_vec(ctx)?;
    let sum: f64 = vals.iter().map(|&v| v as f64).sum();
    DenseTensor::from_f32_slice(ctx, &[1], &[sum as f32])
}

/// Extracts scalar `f64` from a 1-element tensor (validating finiteness).
fn read_bound_scalar(ctx: &ComputeContext, t: &DenseTensor, name: &'static str) -> ComputeResult<f64> {
    if t.numel() != 1 {
        return Err(ComputeError::InvalidArgument(name));
    }
    let v = t.to_f32_vec(ctx)?[0] as f64;
    if !v.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "Tape calculus bound must be finite",
        ));
    }
    Ok(v)
}

impl Tape {
    /// Scales a tracked tensor by a constant scalar `s` on the tape.
    fn scale_const(&mut self, x: &TrackedTensor, s: f32) -> ComputeResult<TrackedTensor> {
        let dims: Vec<i64> = (0..x.data().rank())
            .map(|i| x.data().dims()[i] as i64)
            .collect();
        let n = x.data().numel();
        let sv = vec![s; n];
        let st = DenseTensor::from_f32_slice(self.ctx(), &dims, &sv)?;
        let sl = self.leaf(st, false);
        self.mul(x, &sl)
    }

    /// First-class fixed-bound definite integral `I(θ) = ∫_a^b f(t; θ) dt` recorded on the tape.
    ///
    /// - Under [`CalculusPolicy::UnrollTape`], quadrature panels are unrolled directly onto `self`.
    /// - Under [`CalculusPolicy::LeibnizExact`] (or [`CalculusPolicy::FtcShortCircuit`]), the
    ///   integral is recorded as a single first-class [`CalculusOpKind::DefiniteIntegral`] node
    ///   whose backward pass automatically integrates `∫_a^b g_out^T (∂f/∂θ) dt`.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_definite(
        &mut self,
        params: &[&TrackedTensor],
        a: f64,
        b: f64,
        n_panels: usize,
        rule: QuadratureRule,
        policy: CalculusPolicy,
        integrand: TapeIntegrandFn,
    ) -> ComputeResult<TrackedTensor> {
        let pts = quadrature_nodes_weights(a, b, n_panels, rule)?;

        if policy == CalculusPolicy::UnrollTape {
            let owned_params: Vec<TrackedTensor> = params.iter().map(|p| (*p).clone()).collect();
            let mut acc: Option<TrackedTensor> = None;
            for (t, w) in pts {
                let val = integrand(self, t, &owned_params)?;
                let weighted = self.scale_const(&val, w as f32)?;
                acc = Some(match acc {
                    None => weighted,
                    Some(prev) => self.add(&prev, &weighted)?,
                });
            }
            return acc.ok_or(ComputeError::InvalidArgument(
                "Tape::integrate_definite: empty quadrature rule",
            ));
        }

        let ctx = Arc::clone(self.ctx());
        let param_vals: Vec<DenseTensor> = params.iter().map(|p| p.data().clone()).collect();

        // Forward quadrature (device-resident via axpy_f32, zero parent-tape bloat).
        let mut acc: Option<DenseTensor> = None;
        for &(t, w) in &pts {
            let mut sub = Tape::new(Arc::clone(&ctx));
            let sub_params: Vec<TrackedTensor> =
                param_vals.iter().map(|d| sub.leaf(d.clone(), false)).collect();
            let val = integrand(&mut sub, t, &sub_params)?.data().clone();
            acc = Some(match acc {
                None => scale_f32(&ctx, &val, w as f32)?,
                Some(prev) => axpy_f32(&ctx, &prev, &val, w as f32)?,
            });
        }
        let output = acc.ok_or(ComputeError::InvalidArgument(
            "Tape::integrate_definite: empty quadrature rule",
        ))?;

        let param_requires_grad: Vec<bool> = params.iter().map(|p| p.requires_grad()).collect();
        let param_shapes: Vec<Vec<i64>> = params
            .iter()
            .map(|p| (0..p.data().rank()).map(|i| p.data().dims()[i] as i64).collect())
            .collect();
        let vjp_integrand = Arc::clone(&integrand);
        let vjp_ctx = Arc::clone(&ctx);
        let vjp_pts = pts;

        let vjp = Box::new(
            move |bwd_ctx: &ComputeContext,
                  grad_out: &DenseTensor|
                  -> ComputeResult<Vec<DenseTensor>> {
                let n_p = param_vals.len();
                let mut grad_accs: Vec<Option<DenseTensor>> = vec![None; n_p];
                for &(t, w) in &vjp_pts {
                    let mut sub = Tape::new(Arc::clone(&vjp_ctx));
                    let sub_params: Vec<TrackedTensor> = param_vals
                        .iter()
                        .zip(param_requires_grad.iter())
                        .map(|(d, &rg)| sub.leaf(d.clone(), rg))
                        .collect();
                    let val = vjp_integrand(&mut sub, t, &sub_params)?;
                    let weighted_gout = scale_f32(bwd_ctx, grad_out, w as f32)?;
                    let gs = sub.backward(&val, weighted_gout)?;
                    for (idx, sp) in sub_params.iter().enumerate() {
                        if let Some(gp) = gs.get(sp) {
                            grad_accs[idx] = Some(match grad_accs[idx].take() {
                                None => gp.clone(),
                                Some(prev) => add(bwd_ctx, &prev, gp)?,
                            });
                        }
                    }
                }
                let mut out_grads = Vec::with_capacity(n_p);
                for (idx, acc_g) in grad_accs.into_iter().enumerate() {
                    match acc_g {
                        Some(g) => out_grads.push(g),
                        None => out_grads.push(DenseTensor::zeros_f32(bwd_ctx, &param_shapes[idx])?),
                    }
                }
                Ok(out_grads)
            },
        );

        let kind = CalculusOpKind::DefiniteIntegral {
            a,
            b,
            rule,
            n_panels,
        };
        self.register_calculus_boundary(
            params,
            output,
            CalculusMeta { kind, policy },
            "calculus::definite_integral",
            vjp,
        )
    }

    /// First-class variable-bound definite integral `I(a, b, θ) = ∫_{a}^{b} f(t; θ) dt`.
    ///
    /// Both `a` and `b` are 1-element `[1]` [`TrackedTensor`]s. Backward automatically applies
    /// the exact Leibniz integral rule (and FTC when differentiating solely w.r.t. bounds):
    /// - `∂L/∂a = -⟨g_out, f(a; θ)⟩`
    /// - `∂L/∂b = +⟨g_out, f(b; θ)⟩`
    /// - `∂L/∂θ = ∫_a^b g_out^T (∂f/∂θ) dt`
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_variable_bounds(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        params: &[&TrackedTensor],
        n_panels: usize,
        rule: QuadratureRule,
        policy: CalculusPolicy,
        integrand: TapeIntegrandFn,
    ) -> ComputeResult<TrackedTensor> {
        let ctx = Arc::clone(self.ctx());
        let a_val = read_bound_scalar(&ctx, a.data(), "integrate_variable_bounds: a must be [1]")?;
        let b_val = read_bound_scalar(&ctx, b.data(), "integrate_variable_bounds: b must be [1]")?;
        let pts = quadrature_nodes_weights(a_val, b_val, n_panels, rule)?;

        let param_vals: Vec<DenseTensor> = params.iter().map(|p| p.data().clone()).collect();
        let mut acc: Option<DenseTensor> = None;
        for &(t, w) in &pts {
            let mut sub = Tape::new(Arc::clone(&ctx));
            let sub_params: Vec<TrackedTensor> =
                param_vals.iter().map(|d| sub.leaf(d.clone(), false)).collect();
            let val = integrand(&mut sub, t, &sub_params)?.data().clone();
            acc = Some(match acc {
                None => scale_f32(&ctx, &val, w as f32)?,
                Some(prev) => axpy_f32(&ctx, &prev, &val, w as f32)?,
            });
        }
        let output = acc.ok_or(ComputeError::InvalidArgument(
            "Tape::integrate_variable_bounds: empty quadrature rule",
        ))?;

        let a_req = a.requires_grad();
        let b_req = b.requires_grad();
        let param_requires_grad: Vec<bool> = params.iter().map(|p| p.requires_grad()).collect();
        let param_shapes: Vec<Vec<i64>> = params
            .iter()
            .map(|p| (0..p.data().rank()).map(|i| p.data().dims()[i] as i64).collect())
            .collect();
        let a_shape: Vec<i64> = (0..a.data().rank()).map(|i| a.data().dims()[i] as i64).collect();
        let b_shape: Vec<i64> = (0..b.data().rank()).map(|i| b.data().dims()[i] as i64).collect();
        let any_param_req = param_requires_grad.iter().any(|&r| r);

        let vjp_integrand = Arc::clone(&integrand);
        let vjp_ctx = Arc::clone(&ctx);
        let vjp_pts = pts;

        let vjp = Box::new(
            move |bwd_ctx: &ComputeContext,
                  grad_out: &DenseTensor|
                  -> ComputeResult<Vec<DenseTensor>> {
                let mut out_grads = Vec::with_capacity(2 + param_vals.len());

                // 1. Lower bound gradient: -<grad_out, f(a; theta)> (exact FTC/Leibniz boundary term)
                if a_req {
                    let mut sub_a = Tape::new(Arc::clone(&vjp_ctx));
                    let sp_a: Vec<TrackedTensor> = param_vals
                        .iter()
                        .map(|d| sub_a.leaf(d.clone(), false))
                        .collect();
                    let fa = vjp_integrand(&mut sub_a, a_val, &sp_a)?.data().clone();
                    let dot_a = scalar_dot_tensor(bwd_ctx, grad_out, &fa)?;
                    let neg_dot_a = scale_f32(bwd_ctx, &dot_a, -1.0)?;
                    out_grads.push(neg_dot_a.reshape(&a_shape)?);
                } else {
                    out_grads.push(DenseTensor::zeros_f32(bwd_ctx, &a_shape)?);
                }

                // 2. Upper bound gradient: +<grad_out, f(b; theta)> (exact FTC/Leibniz boundary term)
                if b_req {
                    let mut sub_b = Tape::new(Arc::clone(&vjp_ctx));
                    let sp_b: Vec<TrackedTensor> = param_vals
                        .iter()
                        .map(|d| sub_b.leaf(d.clone(), false))
                        .collect();
                    let fb = vjp_integrand(&mut sub_b, b_val, &sp_b)?.data().clone();
                    let dot_b = scalar_dot_tensor(bwd_ctx, grad_out, &fb)?;
                    out_grads.push(dot_b.reshape(&b_shape)?);
                } else {
                    out_grads.push(DenseTensor::zeros_f32(bwd_ctx, &b_shape)?);
                }

                // 3. Parametric interior integral: ∫_a^b grad_out^T (∂f/∂θ) dt
                //    Under FtcShortCircuit with no active param grads, interior quadrature is skipped!
                if any_param_req {
                    let n_p = param_vals.len();
                    let mut grad_accs: Vec<Option<DenseTensor>> = vec![None; n_p];
                    for &(t, w) in &vjp_pts {
                        let mut sub = Tape::new(Arc::clone(&vjp_ctx));
                        let sp: Vec<TrackedTensor> = param_vals
                            .iter()
                            .zip(param_requires_grad.iter())
                            .map(|(d, &rg)| sub.leaf(d.clone(), rg))
                            .collect();
                        let val = vjp_integrand(&mut sub, t, &sp)?;
                        let weighted_gout = scale_f32(bwd_ctx, grad_out, w as f32)?;
                        let gs = sub.backward(&val, weighted_gout)?;
                        for (idx, p) in sp.iter().enumerate() {
                            if let Some(gp) = gs.get(p) {
                                grad_accs[idx] = Some(match grad_accs[idx].take() {
                                    None => gp.clone(),
                                    Some(prev) => add(bwd_ctx, &prev, gp)?,
                                });
                            }
                        }
                    }
                    for (idx, acc_g) in grad_accs.into_iter().enumerate() {
                        match acc_g {
                            Some(g) => out_grads.push(g),
                            None => {
                                out_grads.push(DenseTensor::zeros_f32(bwd_ctx, &param_shapes[idx])?)
                            }
                        }
                    }
                } else {
                    for shape in &param_shapes {
                        out_grads.push(DenseTensor::zeros_f32(bwd_ctx, shape)?);
                    }
                }

                Ok(out_grads)
            },
        );

        let mut all_inputs: Vec<&TrackedTensor> = Vec::with_capacity(2 + params.len());
        all_inputs.push(a);
        all_inputs.push(b);
        all_inputs.extend_from_slice(params);

        let kind = CalculusOpKind::VariableBoundIntegral {
            rule,
            n_panels,
            has_var_a: a.requires_grad(),
            has_var_b: b.requires_grad(),
        };
        self.register_calculus_boundary(
            &all_inputs,
            output,
            CalculusMeta { kind, policy },
            "calculus::variable_bound_integral",
            vjp,
        )
    }

    /// First-class ODE initial-value solve `z(t1) = z0 + ∫_{t0}^{t1} f(z, t; θ) dt` recorded
    /// as a [`CalculusOpKind::OdeSolve`] node with automatic O(1)-memory Adjoint ODE backpropagation.
    #[allow(clippy::too_many_arguments)]
    pub fn ode_solve_rk4<F, Vz, Vt>(
        &mut self,
        z0: &TrackedTensor,
        theta: &TrackedTensor,
        t0: f64,
        t1: f64,
        steps: usize,
        policy: CalculusPolicy,
        f_dyn: F,
        vjp_z: Vz,
        vjp_theta: Vt,
    ) -> ComputeResult<TrackedTensor>
    where
        F: Fn(&ComputeContext, &DenseTensor, &DenseTensor, f32) -> ComputeResult<DenseTensor>
            + Send
            + Sync
            + 'static,
        Vz: Fn(
                &ComputeContext,
                &DenseTensor,
                &DenseTensor,
                &DenseTensor,
                f32,
            ) -> ComputeResult<DenseTensor>
            + Send
            + Sync
            + 'static,
        Vt: Fn(
                &ComputeContext,
                &DenseTensor,
                &DenseTensor,
                &DenseTensor,
                f32,
            ) -> ComputeResult<DenseTensor>
            + Send
            + Sync
            + 'static,
    {
        if steps == 0 {
            return Err(ComputeError::InvalidArgument(
                "Tape::ode_solve_rk4: steps must be >= 1",
            ));
        }
        let ctx = Arc::clone(self.ctx());
        let solver = NeuralOdeAdjoint::new(steps);
        let theta_val = theta.data().clone();
        let f_dyn = Arc::new(f_dyn);
        let f_fwd = Arc::clone(&f_dyn);
        let z1 = solver.integrate_rk4(
            &ctx,
            z0.data(),
            t0 as f32,
            t1 as f32,
            |c, z, t| f_fwd(c, z, &theta_val, t),
        )?;

        let z1_saved = z1.clone();
        let theta_saved = theta.data().clone();
        let theta_shape: Vec<i64> = (0..theta.data().rank())
            .map(|i| theta.data().dims()[i] as i64)
            .collect();

        let vjp = Box::new(
            move |bwd_ctx: &ComputeContext,
                  grad_out: &DenseTensor|
                  -> ComputeResult<Vec<DenseTensor>> {
                let adj_solver = NeuralOdeAdjoint::new(steps);
                let (_z0_rec, dl_dz0, dl_dtheta) = adj_solver.backward_adjoint(
                    bwd_ctx,
                    &z1_saved,
                    grad_out,
                    &theta_shape,
                    t0 as f32,
                    t1 as f32,
                    |c, z, t| f_dyn(c, z, &theta_saved, t),
                    |c, z, az, t| vjp_z(c, z, &theta_saved, az, t),
                    |c, z, az, t| vjp_theta(c, z, &theta_saved, az, t),
                )?;
                Ok(vec![dl_dz0, dl_dtheta])
            },
        );

        let kind = CalculusOpKind::OdeSolve { t0, t1, steps };
        self.register_calculus_boundary(
            &[z0, theta],
            z1,
            CalculusMeta { kind, policy },
            "calculus::ode_solve_rk4",
            vjp,
        )
    }
}

/// Graph/function-level differentiation transform over a [`Tape`].
///
/// Inspects first-class [`CalculusOpKind`] nodes recorded on the tape so callers and engines can
/// verify, audit, and control how differentiation interacts with integration (FTC short-circuit,
/// Leibniz boundary differentiation, or O(1) Adjoint ODE).
pub struct DifferentialTransform;

impl DifferentialTransform {
    /// Runs reverse-mode differentiation from scalar `loss` and returns both the [`GradStore`] and
    /// an audit log of every first-class calculus node encountered on the tape.
    pub fn backward_with_audit(
        tape: &Tape,
        loss: NodeId,
    ) -> ComputeResult<(GradStore, Vec<CalculusNodeInfo>)> {
        let audit = tape.calculus_ops();
        let grads = tape.backward_from_loss(loss)?;
        Ok((grads, audit))
    }

    /// Runs reverse-mode differentiation from an arbitrary `output` with upstream `grad_out` and
    /// returns both the [`GradStore`] and the calculus-operator audit list.
    pub fn vjp_with_audit(
        tape: &Tape,
        output: &TrackedTensor,
        grad_out: DenseTensor,
    ) -> ComputeResult<(GradStore, Vec<CalculusNodeInfo>)> {
        let audit = tape.calculus_ops();
        let grads = tape.backward(output, grad_out)?;
        Ok((grads, audit))
    }

    /// Direct Fundamental Theorem of Calculus (FTC) transform:
    /// given `F(x) = ∫_a^x f(t; θ) dt` registered under [`CalculusPolicy::FtcShortCircuit`],
    /// evaluates `dF/dx = f(x; θ)` directly at `x` with zero quadrature discretization error.
    pub fn ftc_derivative_at_upper(
        ctx: &Arc<ComputeContext>,
        x_bound: &DenseTensor,
        params: &[DenseTensor],
        integrand: &TapeIntegrandFn,
    ) -> ComputeResult<DenseTensor> {
        if x_bound.dtype() != ScalarDType::F32 || x_bound.numel() != 1 {
            return Err(ComputeError::InvalidArgument(
                "DifferentialTransform::ftc_derivative_at_upper expects scalar [1] F32 bound",
            ));
        }
        let x_val = read_bound_scalar(ctx, x_bound, "x_bound must be [1]")?;
        let mut sub = Tape::new(Arc::clone(ctx));
        let sp: Vec<TrackedTensor> = params.iter().map(|d| sub.leaf(d.clone(), false)).collect();
        Ok(integrand(&mut sub, x_val, &sp)?.data().clone())
    }
}
