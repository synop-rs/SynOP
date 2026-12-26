//! Cross-branch morphisms (`MathBridge<Src, Dst>`) encapsulating bridges such as
//! `So3ExpBridge`, `KernelLiftBridge` (Theta-Lift style), and unitary `FourierBridge` (DFT/IDFT)
//! without polluting the pure `MathSpace` inheritance tree.

use core::f64::consts::PI;
use synop_compute::{ComputeError, ComputeResult};

use crate::algebra::SO3;
use crate::analysis::SpaceSpec;

use super::space::MathSpace;

/// Cross-branch mathematical bridge mapping elements from `Src: MathSpace` into `Dst: MathSpace`
/// without corrupting the pure `MathSpace` inheritance tree (e.g. `ExpMap`, Fourier, Theta Lift).
pub trait MathBridge<Src: MathSpace, Dst: MathSpace> {
    fn bridge_name(&self) -> &'static str;
    fn source_space(&self) -> &Src;
    fn target_space(&self) -> &Dst;
    fn transform(&self, x: &[f64]) -> ComputeResult<Vec<f64>>;

    /// Axiom-checked cross-branch lift: verifies `x ∈ Src`, executes `transform`, and verifies
    /// `y ∈ Dst` within `tol`.
    fn verified_transform(&self, x: &[f64], tol: f64) -> ComputeResult<Vec<f64>> {
        self.source_space().check_axioms(x, tol)?;
        let y = self.transform(x)?;
        self.target_space().check_axioms(&y, tol)?;
        Ok(y)
    }
}

/// Concrete `MathBridge` lifting a 3D Lie algebra vector $\omega \in \mathfrak{so}(3)$ (Analysis/Euclidean)
/// into a 3x3 rotation matrix $R \in SO(3)$ (Algebra).
pub struct So3ExpBridge {
    src: SpaceSpec,
    dst: SO3,
}

impl So3ExpBridge {
    pub fn new() -> Self {
        Self {
            src: SpaceSpec::Free,
            dst: SO3::identity(),
        }
    }
}

impl Default for So3ExpBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl MathBridge<SpaceSpec, SO3> for So3ExpBridge {
    fn bridge_name(&self) -> &'static str {
        "so3_exp_bridge"
    }
    fn source_space(&self) -> &SpaceSpec {
        &self.src
    }
    fn target_space(&self) -> &SO3 {
        &self.dst
    }
    fn transform(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        if x.len() != 3 {
            return Err(ComputeError::InvalidArgument(
                "So3ExpBridge::transform: expected 3D tangent vector omega",
            ));
        }
        let rot = SO3::exp_map([x[0], x[1], x[2]])?;
        Ok(rot.r.to_vec())
    }
}

/// Generic Theta-Lift-style integral kernel bridge: lifts a function/vector `f` on `Src`
/// across a discrete kernel matrix `theta` (weighted by measure `weights`) into `Dst`.
pub struct KernelLiftBridge<Src: MathSpace, Dst: MathSpace> {
    name: &'static str,
    src: Src,
    dst: Dst,
    /// Row-major `[out_dim, in_dim]` kernel matrix $\theta(h_i, g_j) \cdot w_j$.
    weighted_kernel: Vec<f64>,
    in_dim: usize,
    out_dim: usize,
}

impl<Src: MathSpace, Dst: MathSpace> KernelLiftBridge<Src, Dst> {
    pub fn new(
        name: &'static str,
        src: Src,
        dst: Dst,
        weighted_kernel: Vec<f64>,
        in_dim: usize,
        out_dim: usize,
    ) -> ComputeResult<Self> {
        if weighted_kernel.len() != in_dim * out_dim {
            return Err(ComputeError::InvalidArgument(
                "KernelLiftBridge::new: kernel length must equal in_dim * out_dim",
            ));
        }
        Ok(Self {
            name,
            src,
            dst,
            weighted_kernel,
            in_dim,
            out_dim,
        })
    }
}

impl<Src: MathSpace, Dst: MathSpace> MathBridge<Src, Dst> for KernelLiftBridge<Src, Dst> {
    fn bridge_name(&self) -> &'static str {
        self.name
    }
    fn source_space(&self) -> &Src {
        &self.src
    }
    fn target_space(&self) -> &Dst {
        &self.dst
    }
    fn transform(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        if x.len() != self.in_dim {
            return Err(ComputeError::InvalidArgument(
                "KernelLiftBridge::transform: input dimension mismatch",
            ));
        }
        let mut out = vec![0.0_f64; self.out_dim];
        for i in 0..self.out_dim {
            let mut acc = 0.0_f64;
            let row = &self.weighted_kernel[i * self.in_dim..(i + 1) * self.in_dim];
            for j in 0..self.in_dim {
                acc += row[j] * x[j];
            }
            out[i] = acc;
        }
        Ok(out)
    }
}

/// Unitary Discrete Fourier Transform bridge mapping a real signal $x \in \mathbb{R}^N$
/// into its interleaved complex spectrum $[\operatorname{Re}\hat{x}_0, \operatorname{Im}\hat{x}_0, \dots] \in \mathbb{R}^{2N}$:
/// $$\hat{x}_k = \frac{1}{\sqrt{N}} \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N},$$
/// preserving $L_2$ energy exactly (Parseval's theorem: $\|\hat{x}\|_2 = \|x\|_2$).
pub struct FourierBridge {
    len: usize,
    src: SpaceSpec,
    dst: SpaceSpec,
}

impl FourierBridge {
    pub fn new(len: usize) -> ComputeResult<Self> {
        if len == 0 {
            return Err(ComputeError::InvalidArgument(
                "FourierBridge::new: signal length must be >= 1",
            ));
        }
        Ok(Self {
            len,
            src: SpaceSpec::Free,
            dst: SpaceSpec::Free,
        })
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Inverse unitary DFT recovering the real signal $x \in \mathbb{R}^N$ from the interleaved
    /// length-$2N$ complex spectrum.
    pub fn inverse_transform(&self, spectrum: &[f64]) -> ComputeResult<Vec<f64>> {
        if spectrum.len() != 2 * self.len {
            return Err(ComputeError::InvalidArgument(
                "FourierBridge::inverse_transform: expected length 2 * N interleaved spectrum",
            ));
        }
        let n = self.len;
        let norm = 1.0 / (n as f64).sqrt();
        let two_pi_over_n = 2.0 * PI / (n as f64);
        let mut out = vec![0.0f64; n];
        for (t, slot) in out.iter_mut().enumerate() {
            let mut re_acc = 0.0f64;
            for k in 0..n {
                let angle = two_pi_over_n * ((k * t) as f64);
                let (s, c) = angle.sin_cos();
                let xr = spectrum[2 * k];
                let xi = spectrum[2 * k + 1];
                // Re((xr + i xi)(cos + i sin)) = xr*cos - xi*sin
                re_acc += xr * c - xi * s;
            }
            *slot = re_acc * norm;
        }
        Ok(out)
    }
}

impl MathBridge<SpaceSpec, SpaceSpec> for FourierBridge {
    fn bridge_name(&self) -> &'static str {
        "unitary_fourier_bridge"
    }
    fn source_space(&self) -> &SpaceSpec {
        &self.src
    }
    fn target_space(&self) -> &SpaceSpec {
        &self.dst
    }
    fn transform(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        if x.len() != self.len {
            return Err(ComputeError::InvalidArgument(
                "FourierBridge::transform: signal length mismatch",
            ));
        }
        let n = self.len;
        let norm = 1.0 / (n as f64).sqrt();
        let two_pi_over_n = 2.0 * PI / (n as f64);
        let mut out = vec![0.0f64; 2 * n];
        for k in 0..n {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (t, &xt) in x.iter().enumerate() {
                let angle = -two_pi_over_n * ((k * t) as f64);
                let (s, c) = angle.sin_cos();
                re += xt * c;
                im += xt * s;
            }
            out[2 * k] = re * norm;
            out[2 * k + 1] = im * norm;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use synop_compute::ComputeContext;

    use crate::algebra::PrimeField;
    use crate::algebra_engine::AlgebraEngine;
    use crate::analysis::Domain;
    use crate::engine::AnalysisEngine;
    use crate::geometry::{Manifold, PoincareBall};
    use crate::math_hierarchy::engine::MathEngine;
    use crate::math_hierarchy::space::{
        AlgebraicSpace, MeasureSpace, ProbabilitySpace, RiemannianSpace,
    };
    use crate::math_hierarchy::MathBranch;
    use crate::probability::{Normal, ProbabilityEngine};

    use super::*;

    #[test]
    fn math_space_and_engine_hierarchy_is_consistent() {
        let fp = PrimeField::new(17).unwrap();
        assert_eq!(fp.branch(), MathBranch::Algebra);
        assert!(fp.is_discrete());
        assert!(fp.check_axioms(&[0.0, 5.0, 16.0], 1e-9).is_ok());
        assert!(fp.check_axioms(&[17.5], 1e-9).is_err());

        let sphere = Manifold::Sphere;
        assert_eq!(sphere.branch(), MathBranch::Geometry);
        assert!(sphere.check_axioms(&[0.6, 0.8], 1e-6).is_ok());
        assert!(sphere.check_axioms(&[2.0, 0.0], 1e-6).is_err());

        let hyp = PoincareBall::new(1.0).unwrap();
        assert_eq!(hyp.branch(), MathBranch::Geometry);
        let moved = hyp.riemannian_update(&[0.1, 0.2], &[0.5, -0.3], 0.1).unwrap();
        assert!(hyp.check_axioms(&moved, 0.0).is_ok());

        let box_dom = Domain::box_domain(vec![0.0, 0.0], vec![2.0, 3.0]).unwrap();
        assert_eq!(box_dom.branch(), MathBranch::Analysis);
        assert_eq!(box_dom.total_measure(), Some(6.0));

        let norm = Normal::standard();
        assert_eq!(norm.branch(), MathBranch::Probability);
        assert_eq!(norm.total_measure(), Some(1.0));
        assert!(norm.log_density(&[0.0]).unwrap().is_finite());
        assert!(norm.entropy_nats().unwrap() > 1.0);

        let ctx = ComputeContext::cpu(2).unwrap();
        let a_eng = AnalysisEngine::new(Arc::clone(&ctx));
        assert!(a_eng.supports_differential());
        assert_eq!(a_eng.branch(), MathBranch::Analysis);
        assert!(!AlgebraEngine.supports_differential());
        assert_eq!(AlgebraEngine.branch(), MathBranch::Algebra);
        assert!(!ProbabilityEngine::new().supports_differential());
        assert_eq!(ProbabilityEngine::new().branch(), MathBranch::Probability);
    }

    #[test]
    fn math_bridges_exp_theta_and_fourier_parseval() {
        let exp_bridge = So3ExpBridge::new();
        let rot_mat = exp_bridge.verified_transform(&[0.3, -0.4, 0.5], 1e-6).unwrap();
        assert_eq!(rot_mat.len(), 9);

        let kernel = vec![0.7, 0.3, 0.3, 0.7];
        let theta_bridge = KernelLiftBridge::new(
            "theta_like_kernel_lift",
            Manifold::Simplex,
            Manifold::Simplex,
            kernel,
            2,
            2,
        )
        .unwrap();
        let lifted = theta_bridge.verified_transform(&[0.2, 0.8], 1e-6).unwrap();
        assert!((lifted[0] - 0.38).abs() < 1e-9);
        assert!((lifted[1] - 0.62).abs() < 1e-9);
        assert!(theta_bridge.verified_transform(&[-0.5, 1.5], 1e-6).is_err());

        // Unitary FourierBridge: Parseval energy preservation + exact IDFT recovery
        let signal = [1.0, -2.0, 0.5, 3.5, -1.25, 0.75, 2.0, -0.5];
        let fft = FourierBridge::new(signal.len()).unwrap();
        let spec = fft.verified_transform(&signal, 1e-12).unwrap();
        let energy_time: f64 = signal.iter().map(|v| v * v).sum();
        let energy_freq: f64 = spec.iter().map(|v| v * v).sum();
        assert!((energy_time - energy_freq).abs() < 1e-11);

        let recovered = fft.inverse_transform(&spec).unwrap();
        for (a, b) in signal.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
    }
}
