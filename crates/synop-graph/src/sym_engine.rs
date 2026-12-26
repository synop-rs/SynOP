//! Class `133` — Pure-Rust Symbolic Shape Engine (`SymEngine`, `SymVarId`, `SymExpr`, `SymConstraint`).
//! Zero external crates: algebraic canonicalization, bound propagation, divisibility proofs,
//! and runtime dynamic shape guard evaluation.

use core::fmt;
use core::num::NonZeroU32;
use std::collections::BTreeMap;

use synop_compute::{ComputeError, ComputeResult};

/// 4B non-zero symbolic dimension variable ID (`B`, `S`, `H`, ...).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymVarId(NonZeroU32);

impl SymVarId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
    pub const fn raw(self) -> u32 {
        self.0.get()
    }
}

/// Symbolic integer expression AST for dynamic tensor dimensions (`SymInt`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SymExpr {
    Const(i64),
    Var(SymVarId),
    Add(Box<SymExpr>, Box<SymExpr>),
    Mul(Box<SymExpr>, Box<SymExpr>),
    FloorDiv(Box<SymExpr>, Box<SymExpr>),
    Mod(Box<SymExpr>, Box<SymExpr>),
}

impl SymExpr {
    pub fn constant(v: i64) -> Self {
        Self::Const(v)
    }

    pub fn var(id: SymVarId) -> Self {
        Self::Var(id)
    }

    pub fn floor_div(self, rhs: Self) -> Self {
        Self::FloorDiv(Box::new(self), Box::new(rhs)).simplify()
    }

    /// Canonical algebraic simplification (constant folding, identity elimination,
    /// associative constant merging, and `(k * x) / k -> x`, `(k * x) % k -> 0`).
    pub fn simplify(self) -> Self {
        match self {
            Self::Const(c) => Self::Const(c),
            Self::Var(v) => Self::Var(v),
            Self::Add(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (a, b) {
                    (Self::Const(x), Self::Const(y)) => Self::Const(x.saturating_add(y)),
                    (Self::Const(0), x) | (x, Self::Const(0)) => x,
                    (Self::Add(x, c1), Self::Const(c2)) => {
                        if let Self::Const(v1) = *c1 {
                            Self::Add(x, Box::new(Self::Const(v1.saturating_add(c2)))).simplify()
                        } else {
                            Self::Add(Box::new(Self::Add(x, c1)), Box::new(Self::Const(c2)))
                        }
                    }
                    (Self::Const(c), x) => Self::Add(Box::new(x), Box::new(Self::Const(c))),
                    (x, y) if x == y => Self::Mul(Box::new(Self::Const(2)), Box::new(x)).simplify(),
                    (x, y) => Self::Add(Box::new(x), Box::new(y)),
                }
            }
            Self::Mul(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (a, b) {
                    (Self::Const(x), Self::Const(y)) => Self::Const(x.saturating_mul(y)),
                    (Self::Const(0), _) | (_, Self::Const(0)) => Self::Const(0),
                    (Self::Const(1), x) | (x, Self::Const(1)) => x,
                    (Self::Const(c1), Self::Mul(c2, x)) => {
                        if let Self::Const(v2) = *c2 {
                            Self::Mul(Box::new(Self::Const(c1.saturating_mul(v2))), x).simplify()
                        } else {
                            Self::Mul(Box::new(Self::Const(c1)), Box::new(Self::Mul(c2, x)))
                        }
                    }
                    (x, Self::Const(c)) => Self::Mul(Box::new(Self::Const(c)), Box::new(x)),
                    (x, y) => Self::Mul(Box::new(x), Box::new(y)),
                }
            }
            Self::FloorDiv(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (a, b) {
                    (Self::Const(x), Self::Const(y)) if y != 0 => Self::Const(x.div_euclid(y)),
                    (x, Self::Const(1)) => x,
                    (Self::Mul(k, x), Self::Const(d)) if d > 0 => {
                        if let Self::Const(kv) = *k {
                            if kv % d == 0 {
                                return Self::Mul(Box::new(Self::Const(kv / d)), x).simplify();
                            }
                        }
                        Self::FloorDiv(Box::new(Self::Mul(k, x)), Box::new(Self::Const(d)))
                    }
                    (x, y) => Self::FloorDiv(Box::new(x), Box::new(y)),
                }
            }
            Self::Mod(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (a, b) {
                    (Self::Const(x), Self::Const(y)) if y != 0 => Self::Const(x.rem_euclid(y)),
                    (_, Self::Const(1)) => Self::Const(0),
                    (Self::Mul(k, x), Self::Const(d)) if d > 0 => {
                        if let Self::Const(kv) = *k {
                            if kv % d == 0 {
                                return Self::Const(0);
                            }
                        }
                        Self::Mod(Box::new(Self::Mul(k, x)), Box::new(Self::Const(d)))
                    }
                    (x, y) => Self::Mod(Box::new(x), Box::new(y)),
                }
            }
        }
    }

    pub fn eval(&self, bindings: &BTreeMap<SymVarId, i64>) -> ComputeResult<i64> {
        match self {
            Self::Const(c) => Ok(*c),
            Self::Var(v) => bindings
                .get(v)
                .copied()
                .ok_or(ComputeError::InvalidArgument("unbound SymVarId in SymExpr::eval")),
            Self::Add(a, b) => Ok(a.eval(bindings)?.saturating_add(b.eval(bindings)?)),
            Self::Mul(a, b) => Ok(a.eval(bindings)?.saturating_mul(b.eval(bindings)?)),
            Self::FloorDiv(a, b) => {
                let dv = b.eval(bindings)?;
                if dv == 0 {
                    return Err(ComputeError::InvalidArgument("SymExpr division by zero"));
                }
                Ok(a.eval(bindings)?.div_euclid(dv))
            }
            Self::Mod(a, b) => {
                let dv = b.eval(bindings)?;
                if dv == 0 {
                    return Err(ComputeError::InvalidArgument("SymExpr modulo by zero"));
                }
                Ok(a.eval(bindings)?.rem_euclid(dv))
            }
        }
    }
}

impl core::ops::Add for SymExpr {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::Add(Box::new(self), Box::new(rhs)).simplify()
    }
}

impl core::ops::Mul for SymExpr {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::Mul(Box::new(self), Box::new(rhs)).simplify()
    }
}

impl core::ops::Rem for SymExpr {
    type Output = Self;

    fn rem(self, rhs: Self) -> Self::Output {
        Self::Mod(Box::new(self), Box::new(rhs)).simplify()
    }
}

impl fmt::Display for SymExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(c) => write!(f, "{c}"),
            Self::Var(v) => write!(f, "s{}", v.raw()),
            Self::Add(a, b) => write!(f, "({a} + {b})"),
            Self::Mul(a, b) => write!(f, "({a} * {b})"),
            Self::FloorDiv(a, b) => write!(f, "({a} // {b})"),
            Self::Mod(a, b) => write!(f, "({a} % {b})"),
        }
    }
}

/// Symbolic runtime guard constraint checked before graph reuse.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SymConstraint {
    Eq(SymExpr, SymExpr),
    Ge(SymExpr, i64),
    DivisibleBy(SymExpr, i64),
}

impl SymConstraint {
    pub fn check(&self, bindings: &BTreeMap<SymVarId, i64>) -> ComputeResult<bool> {
        match self {
            Self::Eq(a, b) => Ok(a.eval(bindings)? == b.eval(bindings)?),
            Self::Ge(e, lb) => Ok(e.eval(bindings)? >= *lb),
            Self::DivisibleBy(e, d) => {
                if *d <= 0 {
                    return Err(ComputeError::InvalidArgument("DivisibleBy divisor must be > 0"));
                }
                Ok(e.eval(bindings)?.rem_euclid(*d) == 0)
            }
        }
    }
}

/// Pure-Rust Symbolic Shape Engine with interval bounds (`[min, max]`) & guard verification.
#[derive(Debug, Clone, Default)]
pub struct SymEngine {
    next_id: u32,
    names: BTreeMap<SymVarId, String>,
    bounds: BTreeMap<SymVarId, (i64, i64)>,
    constraints: Vec<SymConstraint>,
}

impl SymEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_var(&mut self, name: &str, min_val: i64, max_val: i64) -> SymVarId {
        self.next_id = self.next_id.saturating_add(1).max(1);
        let id = SymVarId(NonZeroU32::new(self.next_id).unwrap_or(NonZeroU32::MIN));
        self.names.insert(id, name.to_string());
        self.bounds.insert(id, (min_val, max_val));
        id
    }

    pub fn add_constraint(&mut self, c: SymConstraint) {
        self.constraints.push(c);
    }

    pub fn bounds_of(&self, expr: &SymExpr) -> (i64, i64) {
        match expr {
            SymExpr::Const(c) => (*c, *c),
            SymExpr::Var(v) => self.bounds.get(v).copied().unwrap_or((i64::MIN / 4, i64::MAX / 4)),
            SymExpr::Add(a, b) => {
                let (al, ah) = self.bounds_of(a);
                let (bl, bh) = self.bounds_of(b);
                (al.saturating_add(bl), ah.saturating_add(bh))
            }
            SymExpr::Mul(a, b) => {
                let (al, ah) = self.bounds_of(a);
                let (bl, bh) = self.bounds_of(b);
                let p0 = al.saturating_mul(bl);
                let p1 = al.saturating_mul(bh);
                let p2 = ah.saturating_mul(bl);
                let p3 = ah.saturating_mul(bh);
                (
                    p0.min(p1).min(p2).min(p3),
                    p0.max(p1).max(p2).max(p3),
                )
            }
            SymExpr::FloorDiv(a, b) => {
                let (al, ah) = self.bounds_of(a);
                if let SymExpr::Const(d) = **b {
                    if d > 0 {
                        return (al.div_euclid(d), ah.div_euclid(d));
                    }
                }
                (i64::MIN / 4, i64::MAX / 4)
            }
            SymExpr::Mod(_, b) => {
                if let SymExpr::Const(d) = **b {
                    if d > 0 {
                        return (0, d - 1);
                    }
                }
                (0, i64::MAX / 4)
            }
        }
    }

    /// Statically proves `a == b` via canonical simplification.
    pub fn prove_eq(&self, a: &SymExpr, b: &SymExpr) -> bool {
        a.clone().simplify() == b.clone().simplify()
    }

    /// Statically proves `expr >= lb` via interval bound propagation.
    pub fn prove_ge(&self, expr: &SymExpr, lb: i64) -> bool {
        let s = expr.clone().simplify();
        self.bounds_of(&s).0 >= lb
    }

    /// Statically proves `expr % d == 0` via canonical simplification or recorded constraints.
    pub fn prove_divisible(&self, expr: &SymExpr, d: i64) -> bool {
        if d <= 0 {
            return false;
        }
        let rem = (expr.clone() % SymExpr::Const(d)).simplify();
        if rem == SymExpr::Const(0) {
            return true;
        }
        self.constraints.iter().any(|c| match c {
            SymConstraint::DivisibleBy(ce, cd) => {
                ce.clone().simplify() == expr.clone().simplify() && (*cd % d == 0)
            }
            _ => false,
        })
    }

    /// Verifies all symbolic bounds & constraints against concrete runtime variable bindings.
    pub fn verify_guards(&self, bindings: &BTreeMap<SymVarId, i64>) -> ComputeResult<bool> {
        for (var, &(lo, hi)) in &self.bounds {
            let Some(&val) = bindings.get(var) else {
                return Ok(false);
            };
            if val < lo || val > hi {
                return Ok(false);
            }
        }
        for c in &self.constraints {
            if !c.check(bindings)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn eval_shape(
        &self,
        shape: &[SymExpr],
        bindings: &BTreeMap<SymVarId, i64>,
    ) -> ComputeResult<Vec<i64>> {
        shape.iter().map(|e| e.eval(bindings)).collect()
    }
}
