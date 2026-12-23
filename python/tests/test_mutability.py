"""End-to-end verification of Python `synop.mutability`:
  1. Immutable-by-default `Access` and rejection of raw in-place operators (`+=`, `-=`, `*=`, `@=`)
  2. Function-mediated `Immutable -> Mutable -> Immutable` transition via `mut_region` + `MutKey`
  3. Escaped `MutKey` / `MutableAccess` revocation and `Access.constant` permanent lock
  4. Differentiable arithmetic operators (`+`, `-`, `*`, `@`, `-a`) backed by `synop.functional`
     under `synop.analysis_engine()` + `loss.backward()` + `optim.AdamW`.
"""

from __future__ import annotations

import pytest

import synop
from synop import Access, MutKey, MutabilityError, mut_region, nn, optim


def test_access_forbids_raw_inplace_and_forged_key() -> None:
    t = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    acc = Access(t)
    assert not acc.is_mutable
    assert not acc.is_locked_constant

    with pytest.raises(MutabilityError):
        acc += t
    with pytest.raises(MutabilityError):
        acc -= t
    with pytest.raises(MutabilityError):
        acc *= 2.0
    with pytest.raises(MutabilityError):
        acc @= t
    with pytest.raises(MutabilityError):
        MutKey(object())


def test_scoped_mut_region_transitions_and_revokes_escaped_handles() -> None:
    t = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    acc = Access(t)
    escaped_handle = []

    with mut_region() as key:
        assert key.is_active
        acc_new, total = acc.in_mut_scope(key, lambda m: (
            escaped_handle.append(m),
            m.apply(lambda cur: synop.functional.scale(cur, 2.0)),
            sum(m.value.tolist()),
        )[-1])
        assert not acc_new.is_mutable
        assert pytest.approx(total, abs=1e-5) == 20.0
        assert acc_new.value.tolist() == pytest.approx([2.0, 4.0, 6.0, 8.0], abs=1e-5)

    # Key is revoked outside `with mut_region()`
    assert not key.is_active
    with pytest.raises(MutabilityError):
        acc_new.in_mut_scope(key, lambda m: m.set(t))

    # Escaped MutableAccess handle is revoked outside `in_mut_scope`
    assert not escaped_handle[0].is_mutable
    with pytest.raises(MutabilityError):
        escaped_handle[0].set(t)


def test_constant_access_cannot_enter_mutable_scope() -> None:
    c = Access.constant(synop.Tensor.from_list([5.0, 6.0], [2]))
    assert c.is_locked_constant
    with mut_region() as key:
        with pytest.raises(MutabilityError):
            c.in_mut_scope(key, lambda m: m.set(m.value))


def test_access_operators_are_differentiable_functions() -> None:
    layer = nn.Linear(3, 2, bias=True, seed=7)
    opt = optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.0)

    x = synop.Tensor.from_list([1.0, -0.5, 0.25, -0.5, 0.75, 1.0], [2, 3])
    shift = Access.constant(synop.Tensor.from_list([0.2, -0.2, 0.2, -0.2], [2, 2]))
    target = synop.Tensor.from_list([1.0, -1.0, -0.5, 0.5], [2, 2])

    losses: list[float] = []
    with synop.analysis_engine() as _eng:
        for _ in range(5):
            opt.zero_grad()
            # Pure functional operators (`*`, `+`) over `Access` record directly on the Tape!
            out = Access(layer(x)) * 2.0 + shift
            assert not out.is_mutable
            loss = nn.functional.mse_loss(out, target)
            losses.append(loss.item())
            loss.backward()
            outcome = opt.step()
            assert outcome["status"] == "applied"

    assert losses[-1] < losses[0], f"expected loss to decrease: {losses}"
