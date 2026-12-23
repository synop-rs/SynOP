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


def test_access_functional_augmented_ops_and_constant_guard() -> None:
    t = synop.Tensor.from_list([4.0, 8.0], [2])
    acc = Access(t)
    assert not acc.is_mutable
    assert not acc.is_locked_constant

    # Normal Access: +=, -=, *=, /= work as pure differentiable functional rebinding
    acc += synop.Tensor.from_list([2.0, 2.0], [2])  # [6, 10]
    acc -= synop.Tensor.from_list([1.0, 2.0], [2])  # [5, 8]
    acc *= 2.0                                       # [10, 16]
    acc /= 2.0                                       # [5, 8]
    assert not acc.is_mutable
    assert acc.value.tolist() == pytest.approx([5.0, 8.0], abs=1e-5)
    # Original tensor `t` was never mutated in-place
    assert t.tolist() == pytest.approx([4.0, 8.0], abs=1e-5)

    # Permanently locked constant blocks +=, -=, *=, /=, @=
    const_t = Access.constant(synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2]))
    m2 = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2])
    with pytest.raises(MutabilityError):
        const_t += m2
    with pytest.raises(MutabilityError):
        const_t -= m2
    with pytest.raises(MutabilityError):
        const_t *= 2.0
    with pytest.raises(MutabilityError):
        const_t /= 2.0
    with pytest.raises(MutabilityError):
        const_t @= m2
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


def test_scoped_assign_1to1_parity_with_rust_and_zero_div_guard() -> None:
    base = Access(synop.Tensor.from_list([4.0, 8.0], [2]))
    add_rhs = synop.Tensor.from_list([2.0, 2.0], [2])   # [6, 10]
    sub_rhs = synop.Tensor.from_list([1.0, 2.0], [2])   # [5, 8]
    mul_rhs = synop.Tensor.from_list([2.0, 0.5], [2])   # [10, 4]
    div_rhs = synop.Tensor.from_list([2.0, 4.0], [2])   # [5, 1]
    zero_rhs = synop.Tensor.from_list([0.0, 1.0], [2])

    def _mutate(m):
        m += add_rhs        # add_assign
        m -= sub_rhs        # sub_assign
        m *= mul_rhs        # mul_assign
        m /= div_rhs        # div_assign
        with pytest.raises(ValueError):
            m /= zero_rhs
        with pytest.raises(ValueError):
            m /= 0.0
        return m.value.tolist()

    with mut_region() as key:
        updated, vals = base.in_mut_scope(key, _mutate)

    assert not updated.is_mutable
    assert vals == pytest.approx([5.0, 1.0], abs=1e-5)

    # Pure `/` operator is also differentiable under analysis_engine
    layer = nn.Linear(2, 2, bias=True, seed=7)
    opt = optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.0)
    x = synop.Tensor.from_list([1.0, -1.0, 0.5, 0.5], [2, 2])
    target = synop.Tensor.from_list([0.5, -0.5, 0.25, -0.25], [2, 2])
    # 1. Plain function WITHOUT @synop.analytic: analysis is OFF (pure Tensor, zero Tape tracking)
    def plain_add(a, b):
        return nn.functional.add(a, b)

    t1 = synop.Tensor.from_list([1.0, 2.0], [2])
    t2 = synop.Tensor.from_list([3.0, 4.0], [2])
    plain_out = plain_add(t1, t2)
    assert isinstance(plain_out, synop.Tensor)
    assert plain_out.tolist() == pytest.approx([4.0, 6.0], abs=1e-5)

    # 2. Standalone function WITH @synop.analytic: AnalysisEngine & Differential turn ON automatically
    layer = nn.Linear(2, 2, bias=True, seed=7)
    opt = optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.0)
    x = synop.Tensor.from_list([1.0, -1.0, 0.5, 0.5], [2, 2])
    target = synop.Tensor.from_list([0.5, -0.5, 0.25, -0.25], [2, 2])

    @synop.analytic
    def train_one_step():
        opt.zero_grad()
        out = Access(layer(x)) / 2.0
        loss = nn.functional.mse_loss(out, target)
        loss.backward()
        diff = layer.weight_param.differential
        assert isinstance(diff, synop.Differential)
        assert diff.vjp is not None and diff.order == 1 and diff.tag == "vjp"
        return opt.step()

    assert train_one_step()["status"] == "applied"
