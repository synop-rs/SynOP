//! Class `129` — Implicit Function Theorem (`ImplicitIftSolver` for Deep Equilibrium Models / Fixed-Point
//! Layers via Layer 2 `KrylovIterativeSolver::solve_gmres`), Continuous-Depth `NeuralOdeAdjoint`
//! (RK4 Forward + O(1)-Memory Backward Augmented Adjoint ODE), and `PinnJetDerivative`
//! (Exact k-th order PDE residuals via nested `DualTensor`).

use synop_compute::{
    add, binary_broadcast, scale_inplace_f32, BackendRegistry, BinaryBroadcastOp, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;
use synop_hal::DeviceHandle;
use synop_tensor::{KrylovIterativeSolver, LinearOperator, Tensor, TensorError, TensorResult};

use crate::forward_dual::{jvp, kth_directional_derivative, DualTensor};

fn l2_diff(ctx: &ComputeContext, a: &DenseTensor, b: &DenseTensor) -> ComputeResult<f64> {
    if a.dtype() == ScalarDType::F64 || b.dtype() == ScalarDType::F64 {
        let av = Tensor::from_dense(a.clone())
            .to_f64_vec(ctx)
            .map_err(|_| ComputeError::InvalidArgument("l2_diff F64 read failed"))?;
        let bv = Tensor::from_dense(b.clone())
            .to_f64_vec(ctx)
            .map_err(|_| ComputeError::InvalidArgument("l2_diff F64 read failed"))?;
        return Ok(av
            .iter()
            .zip(bv.iter())
            .map(|(&x, &y)| {
                let d = x - y;
                d * d
            })
            .sum::<f64>()
            .sqrt());
    }
    let av = a.to_f32_vec(ctx)?;
    let bv = b.to_f32_vec(ctx)?;
    Ok(av
        .iter()
        .zip(bv.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt())
}

// ============================================================================
// 1. Implicit Function Theorem (IFT / DEQ) Solver via Layer 2 GMRES(m)
// ============================================================================

/// Matrix-free linear operator `v -> (I - J_z^T) v` (or `(I - J_z) v`) for IFT adjoint solve.
struct IftAdjointOp<F>
where
    F: Fn(&ComputeContext, &DenseTensor) -> ComputeResult<DenseTensor> + Send + Sync,
{
    dim: usize,
    device: DeviceHandle,
    dtype: ScalarDType,
    vjp_z: F,
}

impl<F> LinearOperator for IftAdjointOp<F>
where
    F: Fn(&ComputeContext, &DenseTensor) -> ComputeResult<DenseTensor> + Send + Sync,
{
    fn shape(&self) -> (usize, usize) {
        (self.dim, self.dim)
    }
    fn dtype(&self) -> ScalarDType {
        self.dtype
    }
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn matvec(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let jtv = (self.vjp_z)(ctx, x.as_dense())
            .map_err(|e| TensorError::Compute(format!("IftAdjointOp vjp_z: {e:?}")))?;
        let out = if x.dtype() == ScalarDType::F32 && jtv.dtype() == ScalarDType::F32 {
            binary_broadcast(ctx, x.as_dense(), &jtv, BinaryBroadcastOp::Sub)
        } else {
            BackendRegistry::global()
                .get(ctx.device_kind())
                .and_then(|b| b.binary_broadcast_typed(ctx, x.as_dense(), &jtv, BinaryBroadcastOp::Sub))
        }
        .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        Ok(Tensor::from_dense(out))
    }
    fn rmatvec(&self, ctx: &ComputeContext, y: &Tensor) -> TensorResult<Tensor> {
        self.matvec(ctx, y)
    }
}

/// Implicit Function Theorem (IFT) solver for fixed-point / DEQ layers `z* = g(z*, theta)`.
/// Forward: fixed-point iteration to convergence `||g(z*, theta) - z*|| < tol`.
/// Backward: O(1)-memory implicit differentiation solving `(I - J_z^T) w = dL/dz*` via Layer 2
/// [`KrylovIterativeSolver::solve_gmres`], then returning `dL/dtheta = VJP_theta(z*, theta; w)`!
pub struct ImplicitIftSolver {
    pub max_fwd_iters: usize,
    pub fwd_tol: f64,
    pub gmres: KrylovIterativeSolver,
}

impl Default for ImplicitIftSolver {
    fn default() -> Self {
        Self {
            max_fwd_iters: 200,
            fwd_tol: 1e-6,
            gmres: KrylovIterativeSolver::for_deq_gmres(32, 128, 1e-6),
        }
    }
}

impl ImplicitIftSolver {
    pub fn solve_fixed_point<G>(
        &self,
        ctx: &ComputeContext,
        z0: &DenseTensor,
        g_fn: G,
    ) -> ComputeResult<(DenseTensor, usize, f64)>
    where
        G: Fn(&ComputeContext, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let mut z = z0.clone();
        for iter in 1..=self.max_fwd_iters {
            let z_next = g_fn(ctx, &z)?;
            let diff = l2_diff(ctx, &z_next, &z)?;
            z = z_next;
            if diff <= self.fwd_tol {
                return Ok((z, iter, diff));
            }
        }
        Err(ComputeError::InvalidArgument(
            "ImplicitIftSolver fixed-point iteration did not converge",
        ))
    }

    /// Computes exact implicit gradient `dL/dtheta = VJP_theta(z*, w)` where `(I - J_z^T) w = dl_dz`
    /// is solved matrix-free via GMRES(m) (ZERO unrolling of forward fixed-point iterations!).
    pub fn implicit_vjp<Vz, Vt>(
        &self,
        ctx: &ComputeContext,
        z_star: &DenseTensor,
        dl_dz: &DenseTensor,
        vjp_z: Vz,
        vjp_theta: Vt,
    ) -> ComputeResult<(DenseTensor, u32, f64)>
    where
        Vz: Fn(&ComputeContext, &DenseTensor) -> ComputeResult<DenseTensor> + Send + Sync,
        Vt: Fn(&ComputeContext, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let op = IftAdjointOp {
            dim: z_star.numel(),
            device: z_star.device(),
            dtype: z_star.dtype(),
            vjp_z,
        };
        let rhs = Tensor::from_dense(dl_dz.clone());
        let (w_tensor, iters, res) = self
            .gmres
            .solve_gmres(ctx, &op, &rhs, None)
            .map_err(|_| ComputeError::InvalidArgument("IFT GMRES adjoint solve failed"))?;
        let grad_theta = vjp_theta(ctx, w_tensor.as_dense())?;
        Ok((grad_theta, iters, res))
    }
}

// ============================================================================
// 2. Continuous-Depth Neural ODE (RK4 Forward + O(1)-Memory Adjoint Backward)
// ============================================================================

/// Continuous-depth Neural ODE solver (`dz/dt = f(z, theta, t)`) with classical 4th-order
/// Runge-Kutta (`RK4`) forward integration and O(1)-memory backward augmented adjoint ODE!
pub struct NeuralOdeAdjoint {
    pub num_steps: usize,
}

impl NeuralOdeAdjoint {
    pub const fn new(num_steps: usize) -> Self {
        Self { num_steps }
    }

    /// 100% device-resident `a + scale_b * b` (zero GPU->CPU host roundtrip!).
    fn lin_comb(
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        scale_b: f32,
    ) -> ComputeResult<DenseTensor> {
        let s_t = DenseTensor::from_f32_slice(ctx, &[1], &[scale_b])?;
        let bs = binary_broadcast(ctx, b, &s_t, BinaryBroadcastOp::Mul)?;
        add(ctx, a, &bs)
    }

    /// Forward RK4 integration from `t0` to `t1`.
    pub fn integrate_rk4<F>(
        &self,
        ctx: &ComputeContext,
        z0: &DenseTensor,
        t0: f32,
        t1: f32,
        f_dyn: F,
    ) -> ComputeResult<DenseTensor>
    where
        F: Fn(&ComputeContext, &DenseTensor, f32) -> ComputeResult<DenseTensor>,
    {
        let dt = (t1 - t0) / (self.num_steps as f32);
        let mut z = z0.clone();
        let mut t = t0;
        for _ in 0..self.num_steps {
            let k1 = f_dyn(ctx, &z, t)?;
            let z2 = Self::lin_comb(ctx, &z, &k1, 0.5 * dt)?;
            let k2 = f_dyn(ctx, &z2, t + 0.5 * dt)?;
            let z3 = Self::lin_comb(ctx, &z, &k2, 0.5 * dt)?;
            let k3 = f_dyn(ctx, &z3, t + 0.5 * dt)?;
            let z4 = Self::lin_comb(ctx, &z, &k3, dt)?;
            let k4 = f_dyn(ctx, &z4, t + dt)?;

            // z += (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
            let s12 = Self::lin_comb(ctx, &k1, &k2, 2.0)?;
            let s123 = Self::lin_comb(ctx, &s12, &k3, 2.0)?;
            let sum_k = add(ctx, &s123, &k4)?;
            z = Self::lin_comb(ctx, &z, &sum_k, dt / 6.0)?;
            t += dt;
        }
        Ok(z)
    }

    /// O(1)-memory backward augmented adjoint ODE (`t1 -> t0`):
    /// Integrates `[z(t), a_z(t), a_theta(t)]` jointly backward via RK4:
    /// - `dz/dt = f(z, t)`
    /// - `da_z/dt = -a_z^T (df/dz)`
    /// - `da_theta/dt = -a_z^T (df/dtheta)`
    ///
    /// Returns `(z0_reconstructed, dL/dz0, dL/dtheta)` with ZERO stored trajectory checkpoints!
    #[allow(clippy::too_many_arguments)]
    pub fn backward_adjoint<F, Vz, Vt>(
        &self,
        ctx: &ComputeContext,
        z1: &DenseTensor,
        dl_dz1: &DenseTensor,
        theta_shape: &[i64],
        t0: f32,
        t1: f32,
        f_dyn: F,
        vjp_z: Vz,
        vjp_theta: Vt,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)>
    where
        F: Fn(&ComputeContext, &DenseTensor, f32) -> ComputeResult<DenseTensor>,
        Vz: Fn(&ComputeContext, &DenseTensor, &DenseTensor, f32) -> ComputeResult<DenseTensor>,
        Vt: Fn(&ComputeContext, &DenseTensor, &DenseTensor, f32) -> ComputeResult<DenseTensor>,
    {
        let dt = (t0 - t1) / (self.num_steps as f32); // negative step (t1 -> t0)
        let mut z = z1.clone();
        let mut az = dl_dz1.clone();
        let mut at = DenseTensor::zeros_f32(ctx, theta_shape)?;
        let mut t = t1;

        let aug_rhs = |z_c: &DenseTensor, az_c: &DenseTensor, t_c: f32| -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
            let dz = f_dyn(ctx, z_c, t_c)?;
            let mut daz = vjp_z(ctx, z_c, az_c, t_c)?;
            scale_inplace_f32(ctx, &mut daz, -1.0)?;
            let mut dat = vjp_theta(ctx, z_c, az_c, t_c)?;
            scale_inplace_f32(ctx, &mut dat, -1.0)?;
            Ok((dz, daz, dat))
        };

        for _ in 0..self.num_steps {
            let (kz1, kaz1, kat1) = aug_rhs(&z, &az, t)?;
            let z2 = Self::lin_comb(ctx, &z, &kz1, 0.5 * dt)?;
            let az2 = Self::lin_comb(ctx, &az, &kaz1, 0.5 * dt)?;
            let (kz2, kaz2, kat2) = aug_rhs(&z2, &az2, t + 0.5 * dt)?;
            let z3 = Self::lin_comb(ctx, &z, &kz2, 0.5 * dt)?;
            let az3 = Self::lin_comb(ctx, &az, &kaz2, 0.5 * dt)?;
            let (kz3, kaz3, kat3) = aug_rhs(&z3, &az3, t + 0.5 * dt)?;
            let z4 = Self::lin_comb(ctx, &z, &kz3, dt)?;
            let az4 = Self::lin_comb(ctx, &az, &kaz3, dt)?;
            let (kz4, kaz4, kat4) = aug_rhs(&z4, &az4, t + dt)?;

            let step_one = |cur: &DenseTensor,
                            k1: &DenseTensor,
                            k2: &DenseTensor,
                            k3: &DenseTensor,
                            k4: &DenseTensor|
             -> ComputeResult<DenseTensor> {
                let s12 = Self::lin_comb(ctx, k1, k2, 2.0)?;
                let s123 = Self::lin_comb(ctx, &s12, k3, 2.0)?;
                let sk = add(ctx, &s123, k4)?;
                Self::lin_comb(ctx, cur, &sk, dt / 6.0)
            };
            z = step_one(&z, &kz1, &kz2, &kz3, &kz4)?;
            az = step_one(&az, &kaz1, &kaz2, &kaz3, &kaz4)?;
            at = step_one(&at, &kat1, &kat2, &kat3, &kat4)?;
            t += dt;
        }
        Ok((z, az, at))
    }
}

// ============================================================================
// 3. PINN Exact Higher-Order PDE Derivatives (`u`, `u_x`, `u_xx`, `u_xxx`, ...)
// ============================================================================

/// Computes exact `(u, du/dx, d^2u/dx^2)` along a coordinate basis direction `e_dir`
/// for Physics-Informed Neural Networks (Heat / Wave / Burgers / Poisson PDEs) via nested `DualTensor`.
pub fn pinn_pde_derivatives<F>(
    ctx: &ComputeContext,
    u_fn: F,
    coords: &DenseTensor,
    dir: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)>
where
    F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
{
    let (u, u_d1) = jvp(ctx, &u_fn, coords, dir)?;
    let u_d2 = kth_directional_derivative(ctx, &u_fn, coords, dir, 2)?;
    Ok((u, u_d1, u_d2))
}
