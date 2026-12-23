//! Analytic-domain `Differential` abstraction.
//!
//! Plain `DenseTensor` / `Tensor` values carry zero differentiation state (zero graph overhead).
//! Inside an `AnalysisEngine`-bound `Module` or an `@analytic`-annotated function, operations
//! produce a [`Differential`] unifying reverse-mode VJP/adjoint, forward-mode JVP/tangent,
//! higher-order derivatives, and integral/ODE sensitivity.

use synop_compute::DenseTensor;

use crate::tape::{GradStore, TrackedTensor};

/// First-class analytic differential generalizing 1st-order `grad` to VJP, JVP, higher-order,
/// and integral/ODE adjoints.
#[derive(Clone)]
pub struct Differential {
    vjp: Option<DenseTensor>,
    jvp: Option<DenseTensor>,
    order: u32,
    tag: &'static str,
}

impl Differential {
    /// Creates a 1st-order reverse-mode VJP / adjoint differential.
    #[inline]
    pub fn from_vjp(vjp: DenseTensor) -> Self {
        Self {
            vjp: Some(vjp),
            jvp: None,
            order: 1,
            tag: "vjp",
        }
    }

    /// Creates a 1st-order forward-mode JVP / tangent differential.
    #[inline]
    pub fn from_jvp(jvp: DenseTensor) -> Self {
        Self {
            vjp: None,
            jvp: Some(jvp),
            order: 1,
            tag: "jvp",
        }
    }

    /// Creates a general differential with explicit order and origin tag
    /// (e.g. `"quadrature_adjoint"`, `"ode_adjoint"`, `"ift"`, `"kth_derivative"`).
    #[inline]
    pub fn new(
        vjp: Option<DenseTensor>,
        jvp: Option<DenseTensor>,
        order: u32,
        tag: &'static str,
    ) -> Self {
        Self {
            vjp,
            jvp,
            order,
            tag,
        }
    }

    #[inline]
    pub fn vjp(&self) -> Option<&DenseTensor> {
        self.vjp.as_ref()
    }

    #[inline]
    pub fn jvp(&self) -> Option<&DenseTensor> {
        self.jvp.as_ref()
    }

    #[inline]
    pub const fn order(&self) -> u32 {
        self.order
    }

    #[inline]
    pub const fn tag(&self) -> &'static str {
        self.tag
    }
}

impl GradStore {
    /// Extracts the reverse-mode [`Differential`] for a tracked node recorded on a `Tape`.
    pub fn differential(&self, t: &TrackedTensor) -> Option<Differential> {
        self.get(t).cloned().map(Differential::from_vjp)
    }
}
