//! SynOP 적분 · ODE 실행 예제 (Rust): AnalysisEngine 정적분, 텐서 적분, 몬테카를로, RK4 ODE.
//!
//! 실행:
//!   CUDA_VISIBLE_DEVICES= cargo run -p synop --example integration_and_ode

use std::sync::Arc;

use synop_autograd::{AnalysisEngine, Domain, QuadratureRule};
use synop_compute::{ComputeContext, DenseTensor};

fn main() {
    let ctx: Arc<ComputeContext> = ComputeContext::cpu(2).expect("cpu ctx");
    let eng = AnalysisEngine::new(Arc::clone(&ctx));

    // 1. 1D 정적분 비교: ∫_0^π sin(x) dx = 2.0
    for (name, rule) in [
        ("trapezoid", QuadratureRule::Trapezoid),
        ("simpson", QuadratureRule::Simpson),
        ("gauss_legendre4", QuadratureRule::GaussLegendre4),
    ] {
        let val = eng
            .integrate_1d(|x| Ok(x.sin()), 0.0, core::f64::consts::PI, 8, rule)
            .expect("sin integral");
        println!(
            "[1D sin] rule={name:<15} value={val:.10} err={:.3e}",
            (val - 2.0).abs()
        );
    }

    let poly = eng
        .integrate_1d(|x| Ok(x * x * x), 0.0, 1.0, 1, QuadratureRule::GaussLegendre4)
        .expect("poly");
    println!(
        "[1D x^3] gl4(1 panel)    value={poly:.10} err={:.3e}",
        (poly - 0.25).abs()
    );

    // 2. 텐서 값 적분: ∫_0^1 [1, t, t^2] dt = [1.0, 0.5, 1/3]
    let t_int = eng
        .integrate_tensor(
            |t| DenseTensor::from_f32_slice(&ctx, &[3], &[1.0, t as f32, (t * t) as f32]),
            0.0,
            1.0,
            4,
            QuadratureRule::Simpson,
        )
        .expect("tensor integral")
        .to_f32_vec(&ctx)
        .expect("host");
    println!(
        "[Tensor] ∫_0^1 [1,t,t^2] dt = [{:.6}, {:.6}, {:.6}]",
        t_int[0], t_int[1], t_int[2]
    );

    // 3. 다차원 몬테카를로 적분: ∫_[0,1]^2 (x + y) dx dy = 1.0
    let box2 = Domain::box_domain(vec![0.0, 0.0], vec![1.0, 1.0]).expect("box2");
    let mc = eng
        .monte_carlo_integrate(&box2, |p| Ok(p[0] + p[1]), 4096, 7)
        .expect("mc");
    println!("[MC 2D ] ∫_[0,1]^2 (x+y) = {mc:.6} err={:.3e}", (mc - 1.0).abs());

    // 4. 연속시간 텐서 ODE 적분: dy/dt = -y, y(0) = [1, 2] -> y(1) = [e^-1, 2e^-1]
    let y0 = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 2.0]).expect("y0");
    let y1 = eng
        .ode_solve_rk4(
            |_t, s| {
                let v = s.to_f32_vec(&ctx)?;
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
    println!(
        "[RK4   ] y(1)=[{:.6}, {:.6}] exact=[{:.6}, {:.6}]",
        y1[0],
        y1[1],
        e_inv,
        2.0 * e_inv
    );

    // 5. 비유한(NaN) 피적분함수 차단 확인
    let nan_res = eng.integrate_1d(|_| Ok(f64::NAN), 0.0, 1.0, 2, QuadratureRule::Simpson);
    println!("[Guard ] NaN integrand blocked: {:?}", nan_res.is_err());
}
