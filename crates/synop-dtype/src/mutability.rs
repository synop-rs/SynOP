//! Compile-time Immutability / Mutability Typestate & Scoped Region Capability Key
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, 0-byte ZST markers).
//!
//! Enforces strict separation between immutable regions (default outside compute/layer functions)
//! and authorized mutable regions (entered with a [`MutKey`] capability token and automatically
//! returning to [`Immutable`] upon scope exit).

use core::fmt;
use core::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Immutable {}
    impl Sealed for super::Mutable {}
}

/// Zero-sized typestate marker: read-only immutable state (default outside mutable regions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Immutable;

/// Zero-sized typestate marker: temporarily unlocked mutable state inside an authorized region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mutable;

/// Sealed compile-time access mode trait implemented only by [`Immutable`] and [`Mutable`].
pub trait AccessMode: sealed::Sealed {
    const IS_MUTABLE: bool;
}

impl AccessMode for Immutable {
    const IS_MUTABLE: bool = false;
}

impl AccessMode for Mutable {
    const IS_MUTABLE: bool = true;
}

/// Errors raised when attempting to enter a mutable scope on a permanently locked constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutabilityError<E = ()> {
    /// Value was locked as a permanent constant (`Access::constant` / `lock`) and cannot be
    /// transitioned to [`Mutable`] even with a valid [`MutKey`].
    LockedConstant,
    /// Inner region closure returned an error.
    Inner(E),
}

impl<E: fmt::Display> fmt::Display for MutabilityError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LockedConstant => {
                write!(f, "cannot transition permanently locked constant to Mutable")
            }
            Self::Inner(e) => write!(f, "{e}"),
        }
    }
}

/// Non-copyable region capability key authorizing temporary `Immutable -> Mutable -> Immutable`
/// transitions inside a scoped compute, layer, optimizer, or accumulator region.
///
/// Outside an authorized region closure (`MutKey::enter_region`), callers cannot forge a `MutKey`,
/// enforcing at compile time that raw mutations only happen inside explicit mutable regions.
#[derive(Debug)]
pub struct MutKey {
    _private: (),
}

impl MutKey {
    /// Enters an authorized mutable execution region, issuing a scoped `&MutKey` that cannot
    /// escape the closure lifetime.
    #[inline]
    pub fn enter_region<R>(f: impl FnOnce(&MutKey) -> R) -> R {
        let key = MutKey { _private: () };
        f(&key)
    }
}

/// Generic compile-time access wrapper usable by ANY SynOP data type (`DenseTensor`, sparse
/// matrices, quantized blocks, scalar buffers, KV caches, or custom user `TensorType`s).
///
/// - Default mode is [`Immutable`]: `as_mut()` does **not exist** at compile time.
/// - Entering `in_mut_scope(&key, |m| ...)` transitions to `Access<T, Mutable>` for the duration
///   of the closure and **automatically returns `Access<T, Immutable>`** on exit.
/// - Values constructed via [`Access::constant`] (or locked via [`Access::lock`]) are permanently
///   immutable and reject even authorized [`MutKey`] transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Access<T, M: AccessMode = Immutable> {
    value: T,
    locked: bool,
    _mode: PhantomData<M>,
}

impl<T> Access<T, Immutable> {
    /// Wraps `value` in the default [`Immutable`] state (unlockable inside a [`MutKey`] region).
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            value,
            locked: false,
            _mode: PhantomData,
        }
    }

    /// Wraps `value` as a **permanently immutable constant** (`tf.constant` semantics).
    /// Attempting to transition it to [`Mutable`] always returns `Err(MutabilityError::LockedConstant)`.
    #[inline]
    pub const fn constant(value: T) -> Self {
        Self {
            value,
            locked: true,
            _mode: PhantomData,
        }
    }

    /// Permanently locks this value as an immutable constant.
    #[inline]
    pub fn lock(mut self) -> Self {
        self.locked = true;
        self
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }

    /// Transitions `Access<T, Immutable>` → `Access<T, Mutable>` for the duration of `f` using
    /// an authorized region [`MutKey`], then **automatically returns `Access<T, Immutable>`**.
    #[inline]
    pub fn in_mut_scope<R, E>(
        self,
        _key: &MutKey,
        f: impl FnOnce(&mut Access<T, Mutable>) -> Result<R, E>,
    ) -> Result<(Access<T, Immutable>, R), MutabilityError<E>> {
        if self.locked {
            return Err(MutabilityError::LockedConstant);
        }
        let mut mutable = Access::<T, Mutable> {
            value: self.value,
            locked: false,
            _mode: PhantomData,
        };
        let out = f(&mut mutable).map_err(MutabilityError::Inner)?;
        let immutable = Access::<T, Immutable> {
            value: mutable.value,
            locked: false,
            _mode: PhantomData,
        };
        Ok((immutable, out))
    }

    /// Borrows `self` mutably inside an authorized [`MutKey`] region, returning to immutable
    /// automatically when the closure ends.
    #[inline]
    pub fn with_mut_ref<R, E>(
        &mut self,
        _key: &MutKey,
        f: impl FnOnce(&mut T) -> Result<R, E>,
    ) -> Result<R, MutabilityError<E>> {
        if self.locked {
            return Err(MutabilityError::LockedConstant);
        }
        f(&mut self.value).map_err(MutabilityError::Inner)
    }
}

impl<T, M: AccessMode> Access<T, M> {
    /// Shared immutable reference (available in both [`Immutable`] and [`Mutable`] states).
    #[inline]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Returns `true` if permanently locked as an immutable constant.
    #[inline]
    pub const fn is_locked_constant(&self) -> bool {
        self.locked
    }

    /// Returns `true` when in the [`Mutable`] typestate.
    #[inline]
    pub const fn is_mutable_state(&self) -> bool {
        M::IS_MUTABLE
    }
}

impl<T> core::convert::AsMut<T> for Access<T, Mutable> {
    /// Exclusive mutable reference — **only exists on `Access<T, Mutable>`**!
    #[inline]
    fn as_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn access_transitions_immutable_to_mutable_and_back() {
        let v: Access<[f32; 4], Immutable> = Access::new([1.0, 2.0, 3.0, 4.0]);
        assert!(!v.is_mutable_state());
        assert!(!v.is_locked_constant());

        let (v_after, sum) = MutKey::enter_region(|key| {
            v.in_mut_scope(key, |m| -> Result<f32, ()> {
                assert!(m.is_mutable_state());
                for x in m.as_mut().iter_mut() {
                    *x *= 2.0;
                }
                Ok(m.as_ref().iter().sum())
            })
        })
        .expect("mut scope succeeds");

        assert!(!v_after.is_mutable_state());
        assert_eq!(v_after.as_ref(), &[2.0, 4.0, 6.0, 8.0]);
        assert!((sum - 20.0).abs() < 1e-6);
    }

    #[test]
    fn locked_constant_cannot_enter_mutable_scope() {
        let c = Access::constant([10.0_f32, 20.0]);
        assert!(c.is_locked_constant());
        let res = MutKey::enter_region(|key| {
            c.in_mut_scope(key, |m| -> Result<(), ()> {
                m.as_mut()[0] = 0.0;
                Ok(())
            })
        });
        assert_eq!(res, Err(MutabilityError::LockedConstant));
    }
}
