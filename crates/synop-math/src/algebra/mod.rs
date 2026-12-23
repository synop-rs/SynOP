//! Branch 1 — Algebra (`finite_field`, `lie_groups`, `linear`).
//!
//! Depends ONLY on `synop-compute` / `synop-dtype` (zero `geometry`/`analysis` dependency).

pub mod finite_field;
pub mod lie_groups;
pub mod linear;

pub use finite_field::{ModRing, PrimeField, chinese_remainder_theorem};
pub use lie_groups::{SE3, SO3};
pub use linear::{
    QrDecomp, SymmetricEigen, cholesky_decomp, householder_qr, jacobi_symmetric_eigen,
    lu_solve_and_det,
};
