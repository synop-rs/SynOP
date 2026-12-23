//! Higher-order differentiation (`jvp`, `kth_derivative`) and numerical integration
//! (`QuadratureRule`, `integrate_1d`, `integrate_tensor`, `ode_solve_rk4`) on [`AnalysisEngine`].

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::NonFiniteError;

use crate::engine::AnalysisEngine;
use crate::forward_dual::{DualTensor, jvp as dual_jvp, kth_directional_derivative};

/// Numerical quadrature rule for definite integration over `[a, b]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadratureRule {
    /// Composite trapezoidal rule (O(h^2)).
    Trapezoid,
    /// Composite Simpson's 1/3 rule (O(h^4)).
    Simpson,
    /// Composite 4-point Gauss-Legendre quadrature (exact up to degree-7 polynomials, O(h^8)).
    GaussLegendre4,
}

// 4-point Gauss-Legendre nodes and weights on [-1, 1].
const GL4_NODES: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];
const GL4_WEIGHTS: [f64; 4] = [
    0.347_854_845_137_453_85,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_85,
];

fn validate_finite_f64(v: f64, op: &'static str, index: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index, kind });
    }
    Ok(v)
}

fn validate_finite_slice_f32(vals: &[f32], op: &'static str) -> ComputeResult<()> {
    for (idx, &v) in vals.iter().enumerate() {
        if let Some(kind) = NonFiniteError::classify_f32(v) {
            return Err(ComputeError::NonFinite { op, index: idx, kind });
        }
    }
    Ok(())
}

/// Generates quadrature `(node, weight)` pairs over `[a, b]` using `n_panels` sub-intervals.
pub fn quadrature_nodes_weights(
    a: f64,
    b: f64,
    n_panels: usize,
    rule: QuadratureRule,
) -> ComputeResult<Vec<(f64, f64)>> {
    validate_finite_f64(a, "CalculusEngine::quadrature", 0)?;
    validate_finite_f64(b, "CalculusEngine::quadrature", 1)?;
    if n_panels == 0 {
        return Err(ComputeError::InvalidArgument(
            "CalculusEngine::quadrature: n_panels must be >= 1",
        ));
    }
    let h = (b - a) / (n_panels as f64);
    let mut pts = Vec::new();
    match rule {
        QuadratureRule::Trapezoid => {
            pts.reserve(n_panels + 1);
            for i in 0..=n_panels {
                let x = a + (i as f64) * h;
                let w = if i == 0 || i == n_panels { 0.5 * h } else { h };
                pts.push((x, w));
            }
        }
        QuadratureRule::Simpson => {
            // Each panel uses 2 sub-steps (midpoint + endpoints), so Simpson is valid for any n_panels >= 1.
            let m = n_panels * 2;
            let hs = (b - a) / (m as f64);
            pts.reserve(m + 1);
            for i in 0..=m {
                let x = a + (i as f64) * hs;
                let coeff = if i == 0 || i == m {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                pts.push((x, coeff * hs / 3.0));
            }
        }
        QuadratureRule::GaussLegendre4 => {
            pts.reserve(n_panels * 4);
            let half_h = 0.5 * h;
            for p in 0..n_panels {
                let left = a + (p as f64) * h;
                let mid = left + half_h;
                for k in 0..4 {
                    pts.push((mid + half_h * GL4_NODES[k], half_h * GL4_WEIGHTS[k]));
                }
            }
        }
    }
    Ok(pts)
}

impl AnalysisEngine {
    /// Forward-mode Jacobian-vector product `(f(primal), J_f(primal) · tangent)`.
    pub fn jvp<F>(
        &self,
        f: F,
        primal: &DenseTensor,
        tangent: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)>
    where
        F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
    {
        dual_jvp(self.ctx(), f, primal, tangent)
    }

    /// Higher-order (`order`-th) directional derivative of `f` at `x` along direction `v`.
    pub fn kth_derivative<F>(
        &self,
        f: F,
        x: &DenseTensor,
        v: &DenseTensor,
        order: usize,
    ) -> ComputeResult<DenseTensor>
    where
        F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
    {
        kth_directional_derivative(self.ctx(), f, x, v, order)
    }

    /// Definite numerical integral `∫_a^b f(t) dt` for a scalar function `f`.
    pub fn integrate_1d<F>(
        &self,
        mut f: F,
        a: f64,
        b: f64,
        n_panels: usize,
        rule: QuadratureRule,
    ) -> ComputeResult<f64>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
    {
        let pts = quadrature_nodes_weights(a, b, n_panels, rule)?;
        let mut acc = 0.0f64;
        for (idx, (t, w)) in pts.into_iter().enumerate() {
            let val = validate_finite_f64(f(t)?, "CalculusEngine::integrate_1d", idx)?;
            acc += w * val;
        }
        validate_finite_f64(acc, "CalculusEngine::integrate_1d", 0)
    }

    /// Definite numerical integral `∫_a^b f(t) dt` for a tensor-valued function `f: f64 -> DenseTensor`.
    pub fn integrate_tensor<F>(
        &self,
        mut f: F,
        a: f64,
        b: f64,
        n_panels: usize,
        rule: QuadratureRule,
    ) -> ComputeResult<DenseTensor>
    where
        F: FnMut(f64) -> ComputeResult<DenseTensor>,
    {
        let pts = quadrature_nodes_weights(a, b, n_panels, rule)?;
        let mut acc: Option<(Vec<i64>, Vec<f64>)> = None;

        for (t, w) in pts {
            let sample = f(t)?;
            let dims: Vec<i64> = (0..sample.rank()).map(|i| sample.dims()[i] as i64).collect();
            let host = sample.to_f32_vec(self.ctx())?;
            validate_finite_slice_f32(&host, "CalculusEngine::integrate_tensor")?;
            match acc.as_mut() {
                None => {
                    let v: Vec<f64> = host.iter().map(|&x| (x as f64) * w).collect();
                    acc = Some((dims, v));
                }
                Some((ref expected_dims, ref mut buf)) => {
                    if *expected_dims != dims {
                        return Err(ComputeError::InvalidArgument(
                            "CalculusEngine::integrate_tensor: integrand tensor shape changed across nodes",
                        ));
                    }
                    for (dst, &x) in buf.iter_mut().zip(host.iter()) {
                        *dst += (x as f64) * w;
                    }
                }
            }
        }

        let (dims, buf) = acc.ok_or(ComputeError::InvalidArgument(
            "CalculusEngine::integrate_tensor: empty quadrature nodes",
        ))?;
        let out_f32: Vec<f32> = buf.into_iter().map(|v| v as f32).collect();
        validate_finite_slice_f32(&out_f32, "CalculusEngine::integrate_tensor")?;
        DenseTensor::from_f32_slice(self.ctx(), &dims, &out_f32)
    }

    /// Integrates the tensor ODE `dy/dt = rhs(t, y)` from `t0` to `t1` using classical 4th-order RK4.
    pub fn ode_solve_rk4<F>(
        &self,
        mut rhs: F,
        y0: &DenseTensor,
        t0: f64,
        t1: f64,
        steps: usize,
    ) -> ComputeResult<DenseTensor>
    where
        F: FnMut(f64, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        validate_finite_f64(t0, "CalculusEngine::ode_solve_rk4", 0)?;
        validate_finite_f64(t1, "CalculusEngine::ode_solve_rk4", 1)?;
        if steps == 0 {
            return Err(ComputeError::InvalidArgument(
                "CalculusEngine::ode_solve_rk4: steps must be >= 1",
            ));
        }

        let h = (t1 - t0) / (steps as f64);

        // Device-resident fast-path for GPU/accelerator tensors (zero host roundtrips per RK4 substep).
        if self.ctx().device_kind() != synop_hal::DeviceKind::CPU {
            let ctx = self.ctx();
            let hf = h as f32;
            let half_h = 0.5 * hf;
            let sixth_h = hf / 6.0;
            let mut y = y0.clone();
            for s in 0..steps {
                let t = t0 + (s as f64) * h;
                let k1 = rhs(t, &y)?;
                let y_k2 = synop_compute::add(ctx, &y, &synop_compute::scale_f32(ctx, &k1, half_h)?)?;
                let k2 = rhs(t + 0.5 * h, &y_k2)?;
                let y_k3 = synop_compute::add(ctx, &y, &synop_compute::scale_f32(ctx, &k2, half_h)?)?;
                let k3 = rhs(t + 0.5 * h, &y_k3)?;
                let y_k4 = synop_compute::add(ctx, &y, &synop_compute::scale_f32(ctx, &k3, hf)?)?;
                let k4 = rhs(t + h, &y_k4)?;

                // dy = (h/6) * (k1 + 2*k2 + 2*k3 + k4)
                let k23 = synop_compute::add(ctx, &k2, &k3)?;
                let two_k23 = synop_compute::scale_f32(ctx, &k23, 2.0)?;
                let k14 = synop_compute::add(ctx, &k1, &k4)?;
                let sum_k = synop_compute::add(ctx, &k14, &two_k23)?;
                let dy = synop_compute::scale_f32(ctx, &sum_k, sixth_h)?;
                y = synop_compute::add(ctx, &y, &dy)?;
            }
            // Single end-of-solve scalar finiteness guard (O(1) device check)
            let norm2 = synop_compute::l2_norm_sq(ctx, &y)?;
            validate_finite_f64(norm2, "CalculusEngine::ode_solve_rk4", 0)?;
            return Ok(y);
        }

        let dims: Vec<i64> = (0..y0.rank()).map(|i| y0.dims()[i] as i64).collect();
        let mut y = y0.to_f32_vec(self.ctx())?;
        validate_finite_slice_f32(&y, "CalculusEngine::ode_solve_rk4")?;
        let n = y.len();

        let eval = |rhs: &mut F, t: f64, state: &[f32]| -> ComputeResult<Vec<f32>> {
            let tensor = DenseTensor::from_f32_slice(self.ctx(), &dims, state)?;
            let out = rhs(t, &tensor)?.to_f32_vec(self.ctx())?;
            if out.len() != n {
                return Err(ComputeError::InvalidArgument(
                    "CalculusEngine::ode_solve_rk4: rhs output shape mismatch",
                ));
            }
            validate_finite_slice_f32(&out, "CalculusEngine::ode_solve_rk4")?;
            Ok(out)
        };

        let mut tmp = vec![0.0f32; n];
        for s in 0..steps {
            let t = t0 + (s as f64) * h;
            let k1 = eval(&mut rhs, t, &y)?;

            for i in 0..n {
                tmp[i] = ((y[i] as f64) + 0.5 * h * (k1[i] as f64)) as f32;
            }
            let k2 = eval(&mut rhs, t + 0.5 * h, &tmp)?;

            for i in 0..n {
                tmp[i] = ((y[i] as f64) + 0.5 * h * (k2[i] as f64)) as f32;
            }
            let k3 = eval(&mut rhs, t + 0.5 * h, &tmp)?;

            for i in 0..n {
                tmp[i] = ((y[i] as f64) + h * (k3[i] as f64)) as f32;
            }
            let k4 = eval(&mut rhs, t + h, &tmp)?;

            for i in 0..n {
                let dy = (h / 6.0)
                    * ((k1[i] as f64) + 2.0 * (k2[i] as f64) + 2.0 * (k3[i] as f64) + (k4[i] as f64));
                y[i] = ((y[i] as f64) + dy) as f32;
            }
            validate_finite_slice_f32(&y, "CalculusEngine::ode_solve_rk4")?;
        }

        DenseTensor::from_f32_slice(self.ctx(), &dims, &y)
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::ComputeContext;

    use super::*;

    #[test]
    fn calculus_engine_quadrature_exactness_and_nan_guard() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let eng = AnalysisEngine::new(ctx);

        // ∫_0^π sin(x) dx = 2.0
        let area = eng
            .integrate_1d(|x| Ok(x.sin()), 0.0, core::f64::consts::PI, 8, QuadratureRule::GaussLegendre4)
            .expect("sin integral");
        assert!((area - 2.0).abs() < 1e-10, "expected 2.0, got {area}");

        // ∫_0^1 x^3 dx = 0.25 (exact in 1 panel with Gauss-Legendre 4!)
        let poly = eng
            .integrate_1d(|x| Ok(x * x * x), 0.0, 1.0, 1, QuadratureRule::GaussLegendre4)
            .expect("poly integral");
        assert!((poly - 0.25).abs() < 1e-14, "expected 0.25, got {poly}");

        // Non-finite integrand must be rejected
        let err = eng.integrate_1d(|_| Ok(f64::NAN), 0.0, 1.0, 2, QuadratureRule::Simpson);
        assert!(matches!(err, Err(ComputeError::NonFinite { .. })));
    }

    #[test]
    fn calculus_engine_tensor_integral_and_rk4_ode() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let eng = AnalysisEngine::new(ctx.clone());

        // ∫_0^1 [1, t, t^2] dt = [1.0, 0.5, 1/3]
        let t_int = eng
            .integrate_tensor(
                |t| {
                    DenseTensor::from_f32_slice(
                        &ctx,
                        &[3],
                        &[1.0, t as f32, (t * t) as f32],
                    )
                },
                0.0,
                1.0,
                4,
                QuadratureRule::Simpson,
            )
            .expect("tensor integral")
            .to_f32_vec(&ctx)
            .expect("host");
        assert!((t_int[0] - 1.0).abs() < 1e-5);
        assert!((t_int[1] - 0.5).abs() < 1e-5);
        assert!((t_int[2] - (1.0 / 3.0)).abs() < 1e-5);

        // dy/dt = -y, y(0) = [1.0, 2.0] => y(1) = [e^-1, 2 e^-1]
        let y0 = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 2.0]).expect("y0");
        let y1 = eng
            .ode_solve_rk4(
                |_t, y| {
                    let v = y.to_f32_vec(&ctx)?;
                    let neg: Vec<f32> = v.into_iter().map(|x| -x).collect();
                    DenseTensor::from_f32_slice(&ctx, &[2], &neg)
                },
                &y0,
                0.0,
                1.0,
                20,
            )
            .expect("rk4")
            .to_f32_vec(&ctx)
            .expect("host");
        let e_inv = (-1.0f32).exp();
        assert!((y1[0] - e_inv).abs() < 1e-5, "got {}", y1[0]);
        assert!((y1[1] - 2.0 * e_inv).abs() < 1e-5, "got {}", y1[1]);
    }

    #[test]
    fn calculus_engine_jvp_and_kth_derivative() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let eng = AnalysisEngine::new(ctx.clone());
        let x = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 3.0]).expect("x");
        let v = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 1.0]).expect("v");

        // f(x) = x^2 => f'(x) = 2x = [4, 6], f''(x) = [2, 2]
        let (primal, tangent) = eng.jvp(|c, d| d.mul(c, d), &x, &v).expect("jvp");
        assert_eq!(primal.to_f32_vec(&ctx).expect("p"), vec![4.0, 9.0]);
        assert_eq!(tangent.to_f32_vec(&ctx).expect("t"), vec![4.0, 6.0]);

        let d2 = eng
            .kth_derivative(|c, d| d.mul(c, d), &x, &v, 2)
            .expect("2nd deriv")
            .to_f32_vec(&ctx)
            .expect("host");
        assert!((d2[0] - 2.0).abs() < 1e-4);
        assert!((d2[1] - 2.0).abs() < 1e-4);
    }
}
