//! Pre-execution `AlgebraEngine`: morphism composition verification, Lie group chain folding,
//! and group equivariance verification.

use synop_compute::ComputeResult;

use crate::algebra::{SE3, SO3};
use crate::analysis::SpaceSpec;

/// Algebraic specification of a neural layer as a morphism `input_space -> output_space`.
#[derive(Clone, Debug)]
pub struct MorphismSpec {
    pub name: String,
    pub input_space: SpaceSpec,
    pub output_space: SpaceSpec,
}

impl MorphismSpec {
    pub fn new(name: impl Into<String>, input_space: SpaceSpec, output_space: SpaceSpec) -> Self {
        Self {
            name: name.into(),
            input_space,
            output_space,
        }
    }
}

/// Result of checking domain/codomain compatibility across a composed morphism chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositionReport {
    pub valid: bool,
    pub mismatch_index: Option<usize>,
    pub detail: String,
}

/// Result of testing group equivariance `||f(g·x) - g·f(x)||_2 <= tol`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquivarianceReport {
    pub max_error: f64,
    pub is_equivariant: bool,
    pub num_trials: usize,
}

/// Pre-execution Algebraic Engine for morphism composition, Lie group folding, and equivariance checks.
pub struct AlgebraEngine;

impl AlgebraEngine {
    /// Verifies that `chain[i].output_space` is compatible with `chain[i+1].input_space`.
    /// `SpaceSpec::Free` is universally compatible as an input space.
    pub fn verify_composition(chain: &[MorphismSpec]) -> CompositionReport {
        if chain.len() <= 1 {
            return CompositionReport {
                valid: true,
                mismatch_index: None,
                detail: "valid composition".to_string(),
            };
        }
        for i in 0..(chain.len() - 1) {
            let out_s = &chain[i].output_space;
            let in_s = &chain[i + 1].input_space;
            let compatible = matches!(in_s, SpaceSpec::Free) || out_s == in_s;
            if !compatible {
                return CompositionReport {
                    valid: false,
                    mismatch_index: Some(i),
                    detail: format!(
                        "morphism mismatch between '{}' (out={:?}) and '{}' (in={:?})",
                        chain[i].name, out_s, chain[i + 1].name, in_s
                    ),
                };
            }
        }
        CompositionReport {
            valid: true,
            mismatch_index: None,
            detail: "valid composition".to_string(),
        }
    }

    /// Algebraically folds a sequence of 3D rotations `[R_1, R_2, ..., R_n]` into `R_n ... R_2 R_1`
    /// (applying `R_1` first, then `R_2`, ..., then `R_n`).
    pub fn fold_so3_chain(rotations: &[SO3]) -> SO3 {
        let mut acc = SO3::identity();
        for r in rotations {
            acc = r.compose(&acc);
        }
        acc
    }

    /// Algebraically folds a sequence of 3D rigid transforms `[T_1, ..., T_n]` into `T_n ... T_1`.
    pub fn fold_se3_chain(transforms: &[SE3]) -> SE3 {
        let mut acc = SE3::identity();
        for t in transforms {
            acc = t.compose(&acc);
        }
        acc
    }

    /// Empirically verifies $SO(3)$-equivariance `f(R·x) == R·f(x)` across axis-angle probes.
    pub fn check_so3_equivariance<F>(
        mut f: F,
        x: [f64; 3],
        omegas: &[[f64; 3]],
        tol: f64,
    ) -> ComputeResult<EquivarianceReport>
    where
        F: FnMut([f64; 3]) -> ComputeResult<[f64; 3]>,
    {
        let fx = f(x)?;
        let mut max_error = 0.0f64;
        for &omega in omegas {
            let r = SO3::exp_map(omega)?;
            let lhs = f(r.act(x))?;
            let rhs = r.act(fx);
            let err = ((lhs[0] - rhs[0]).powi(2)
                + (lhs[1] - rhs[1]).powi(2)
                + (lhs[2] - rhs[2]).powi(2))
            .sqrt();
            if err > max_error {
                max_error = err;
            }
        }
        Ok(EquivarianceReport {
            max_error,
            is_equivariant: max_error <= tol,
            num_trials: omegas.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Domain, Manifold};

    #[test]
    fn composition_verifies_matching_and_catches_mismatch() {
        let simplex = SpaceSpec::Intrinsic(Manifold::Simplex);
        let sphere = SpaceSpec::Intrinsic(Manifold::Sphere);

        let ok = AlgebraEngine::verify_composition(&[
            MorphismSpec::new("softmax", SpaceSpec::Free, simplex.clone()),
            MorphismSpec::new("kl_head", simplex.clone(), SpaceSpec::Free),
        ]);
        assert!(ok.valid);

        let bad = AlgebraEngine::verify_composition(&[
            MorphismSpec::new("softmax", SpaceSpec::Free, simplex),
            MorphismSpec::new("spherical_attn", sphere, SpaceSpec::Free),
        ]);
        assert!(!bad.valid);
        assert_eq!(bad.mismatch_index, Some(0));
    }

    #[test]
    fn fold_so3_se3_and_equivariance() {
        let r1 = SO3::exp_map([0.2, 0.0, 0.0]).expect("r1");
        let r2 = SO3::exp_map([0.0, -0.4, 0.3]).expect("r2");
        let folded = AlgebraEngine::fold_so3_chain(&[r1, r2]);
        let v = [1.0, 2.0, -1.5];
        let step_by_step = r2.act(r1.act(v));
        let single = folded.act(v);
        for i in 0..3 {
            assert!((step_by_step[i] - single[i]).abs() < 1e-12);
        }

        // f(x) = 3 * x is SO(3)-equivariant
        let rep_eq = AlgebraEngine::check_so3_equivariance(
            |p| Ok([3.0 * p[0], 3.0 * p[1], 3.0 * p[2]]),
            v,
            &[[0.5, -0.2, 0.1], [-0.3, 0.7, -0.4]],
            1e-10,
        )
        .expect("eq");
        assert!(rep_eq.is_equivariant);

        // f(x) = [x[0], 0, 0] breaks SO(3)-equivariance
        let rep_bad = AlgebraEngine::check_so3_equivariance(
            |p| Ok([p[0], 0.0, 0.0]),
            v,
            &[[0.0, 0.0, 1.0]],
            1e-6,
        )
        .expect("non-eq");
        assert!(!rep_bad.is_equivariant);

        let _ = Domain::interval(0.0, 1.0).expect("domain");
    }
}
