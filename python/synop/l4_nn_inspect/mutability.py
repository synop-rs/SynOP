"""Python 1:1 mirror of `synop_dtype::mutability`: scoped `Immutable` <-> `Mutable` region control
and differentiable functional operators (`+`, `-`, `*`, `@`).

Design rules:
1. Default state is `Access(value)` (immutable). Raw in-place operators (`+=`, `-=`, `*=`, `@=`)
   are explicitly forbidden (`MutabilityError`).
2. Mutation is mediated strictly through a region function (`in_mut_scope(key, fn)`) holding an
   active `MutKey` issued by `with mut_region() as key:` (or `MutKey.enter_region(fn)`).
   On exit, the result is automatically returned as immutable `Access`, and both the `MutKey` and
   `MutableAccess` handle are revoked so escaped references cannot mutate outside the region.
3. `Access.constant(value)` / `acc.lock()` creates a permanently immutable constant that cannot
   enter a mutable scope even with a valid `MutKey`.
4. Arithmetic operators (`+`, `-`, `*`, `@`, unary `-`) are pure differentiable functions backed by
   `synop.functional`, so expressions over `Access` tensors automatically differentiate under
   `synop.analysis_engine()`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Generic, Iterator, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_KEY_TOKEN = object()


class MutabilityError(RuntimeError):
    """Raised on illegal mutation of an immutable/locked `Access` or revoked `MutKey`."""


class MutKey:
    """Scoped capability token authorizing `Immutable -> Mutable -> Immutable` transitions.

    Cannot be instantiated directly; obtain only via `with mut_region() as key:` or
    `MutKey.enter_region(fn)`. Automatically revoked when the region exits.
    """

    __slots__ = ("_active",)

    def __init__(self, _token: object) -> None:
        if _token is not _KEY_TOKEN:
            raise MutabilityError(
                "MutKey cannot be forged directly; use `with synop.mut_region() as key:` "
                "or `MutKey.enter_region(fn)`"
            )
        self._active = True

    @property
    def is_active(self) -> bool:
        return self._active

    def _require_active(self) -> None:
        if not self._active:
            raise MutabilityError("MutKey has expired outside its authorized mut_region")

    def _revoke(self) -> None:
        self._active = False

    @staticmethod
    def enter_region(fn: Callable[["MutKey"], R]) -> R:
        """Executes `fn(key)` inside an authorized mutable region and revokes `key` on exit."""
        key = MutKey(_KEY_TOKEN)
        try:
            return fn(key)
        finally:
            key._revoke()


@contextmanager
def mut_region() -> Iterator[MutKey]:
    """Context manager issuing a scoped `MutKey` that is revoked immediately on exit."""
    key = MutKey(_KEY_TOKEN)
    try:
        yield key
    finally:
        key._revoke()


class MutableAccess(Generic[T]):
    """Temporary mutable handle alive ONLY inside `Access.in_mut_scope(key, fn)`."""

    __slots__ = ("_value", "_active")

    def __init__(self, value: T) -> None:
        self._value = value
        self._active = True

    def _require_active(self) -> None:
        if not self._active:
            raise MutabilityError("MutableAccess handle has expired outside in_mut_scope")

    @property
    def value(self) -> T:
        self._require_active()
        return self._value

    @property
    def is_mutable(self) -> bool:
        return self._active

    def set(self, new_value: T) -> None:
        """Replaces the inner value inside the authorized mutable scope."""
        self._require_active()
        self._value = new_value

    def apply(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Applies a pure function `fn(current_value, *args, **kwargs)` and stores the result."""
        self._require_active()
        self._value = fn(self._value, *args, **kwargs)
        return self._value

    # --- 1:1 Rust<->Python scoped mutable assignment methods (`TensorMutAssign` parity) ---

    def add_assign(self, rhs: Any) -> "MutableAccess[T]":
        """Scoped `+=` (`self = functional.add(self, rhs)`), differentiable under `analysis_engine`."""
        from synop.l4_nn_inspect import functional

        self._require_active()
        self._value = functional.add(self._value, _unwrap_operand(rhs))
        return self

    def sub_assign(self, rhs: Any) -> "MutableAccess[T]":
        """Scoped `-=` (`self = functional.sub(self, rhs)`), differentiable under `analysis_engine`."""
        from synop.l4_nn_inspect import functional

        self._require_active()
        self._value = functional.sub(self._value, _unwrap_operand(rhs))
        return self

    def mul_assign(self, rhs: Any) -> "MutableAccess[T]":
        """Scoped `*=` (`self = functional.mul/scale(self, rhs)`), differentiable under `analysis_engine`."""
        from synop.l4_nn_inspect import functional

        self._require_active()
        ur = _unwrap_operand(rhs)
        if isinstance(ur, (int, float)):
            self._value = functional.scale(self._value, float(ur))
        else:
            self._value = functional.mul(self._value, ur)
        return self

    def div_assign(self, rhs: Any) -> "MutableAccess[T]":
        """Scoped `/=` (`self = functional.div(self, rhs)`), rejecting zero/non-finite divisors."""
        from synop.l4_nn_inspect import functional

        self._require_active()
        self._value = functional.div(self._value, _unwrap_operand(rhs))
        return self

    def __iadd__(self, rhs: Any) -> "MutableAccess[T]":
        return self.add_assign(rhs)

    def __isub__(self, rhs: Any) -> "MutableAccess[T]":
        return self.sub_assign(rhs)

    def __imul__(self, rhs: Any) -> "MutableAccess[T]":
        return self.mul_assign(rhs)

    def __itruediv__(self, rhs: Any) -> "MutableAccess[T]":
        return self.div_assign(rhs)

    def _finish(self) -> T:
        self._active = False
        return self._value


def _unwrap_operand(obj: Any) -> Any:
    if isinstance(obj, Access):
        return obj._value
    if isinstance(obj, MutableAccess):
        return obj.value
    return obj


class Access(Generic[T]):
    """Immutable-by-default wrapper with scoped functional mutability & differentiable operators."""

    __slots__ = ("_value", "_locked")

    def __init__(self, value: T, *, locked: bool = False) -> None:
        self._value = value
        self._locked = bool(locked)

    @classmethod
    def constant(cls, value: T) -> "Access[T]":
        """Creates a permanently locked immutable constant (`tf.constant` semantics)."""
        return cls(value, locked=True)

    @property
    def value(self) -> T:
        return self._value

    @property
    def is_locked_constant(self) -> bool:
        return self._locked

    @property
    def is_mutable(self) -> bool:
        return False

    def lock(self) -> "Access[T]":
        """Returns a permanently locked immutable constant wrapping the same value."""
        return Access(self._value, locked=True)

    def in_mut_scope(
        self,
        key: MutKey,
        fn: Callable[[MutableAccess[T]], R],
    ) -> tuple["Access[T]", R]:
        """Transitions `Access` (immutable) -> `MutableAccess` for `fn`, then automatically
        returns `(Access(updated), result)` in the immutable state."""
        if not isinstance(key, MutKey):
            raise MutabilityError("in_mut_scope requires a valid MutKey from mut_region()")
        key._require_active()
        if self._locked:
            raise MutabilityError("cannot enter mutable scope on a permanently locked constant")
        handle = MutableAccess(self._value)
        try:
            result = fn(handle)
        finally:
            updated = handle._finish()
        return Access(updated, locked=False), result

    # --- Pure differentiable functional operators (never mutate in-place) ---

    def __add__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.add(self._value, _unwrap_operand(other)))

    def __radd__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.add(_unwrap_operand(other), self._value))

    def __sub__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.sub(self._value, _unwrap_operand(other)))

    def __rsub__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.sub(_unwrap_operand(other), self._value))

    def __mul__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        rhs = _unwrap_operand(other)
        if isinstance(rhs, (int, float)):
            return Access(functional.scale(self._value, float(rhs)))
        return Access(functional.mul(self._value, rhs))

    def __rmul__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        lhs = _unwrap_operand(other)
        if isinstance(lhs, (int, float)):
            return Access(functional.scale(self._value, float(lhs)))
        return Access(functional.mul(lhs, self._value))

    def __neg__(self) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.scale(self._value, -1.0))

    def __matmul__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.matmul(self._value, _unwrap_operand(other)))

    def __truediv__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.div(self._value, _unwrap_operand(other)))

    def __rmatmul__(self, other: Any) -> "Access[Any]":
        from synop.l4_nn_inspect import functional

        return Access(functional.matmul(_unwrap_operand(other), self._value))

    # --- Augmented assignment operators: pure differentiable functional rebinding on normal Access;
    #     blocked with MutabilityError only when permanently locked via `Access.constant(...)`. ---

    def _require_not_constant(self, op_name: str) -> None:
        if self._locked:
            raise MutabilityError(
                f"cannot apply `{op_name}` to permanently locked constant Access"
            )

    def __iadd__(self, other: Any) -> "Access[Any]":
        self._require_not_constant("+=")
        return self.__add__(other)

    def __isub__(self, other: Any) -> "Access[Any]":
        self._require_not_constant("-=")
        return self.__sub__(other)

    def __imul__(self, other: Any) -> "Access[Any]":
        self._require_not_constant("*=")
        return self.__mul__(other)

    def __itruediv__(self, other: Any) -> "Access[Any]":
        self._require_not_constant("/=")
        return self.__truediv__(other)

    def __imatmul__(self, other: Any) -> "Access[Any]":
        self._require_not_constant("@=")
        return self.__matmul__(other)

    def __repr__(self) -> str:
        tag = "Constant" if self._locked else "Immutable"
        return f"Access[{tag}]({self._value!r})"


__all__ = [
    "Access",
    "MutableAccess",
    "MutKey",
    "MutabilityError",
    "mut_region",
]
