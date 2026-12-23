"""Tests for first-class Calculus Operators on `Tape` and `DifferentialTransform` in Python."""

import math
import synop
from synop.analysis import (
    CalculusNodeInfo,
    CalculusPolicy,
    DifferentialTransform,
    QuadratureRule,
)
from synop.autograd import Tape


def test_python_ftc_variable_upper_bound_and_audit():
    tape = Tape()
    a = tape.leaf(synop.Tensor.from_list([0.0], [1]), requires_grad=False)
    x_val = 1.25
    x = tape.leaf(synop.Tensor.from_list([x_val], [1]), requires_grad=True)

    def integrand(sub_tape, t, _params):
        val = math.sin(t) + t * t
        return sub_tape.leaf(synop.Tensor.from_list([val], [1]), requires_grad=False)

    integral = tape.integrate_variable_bounds(
        a,
        x,
        [],
        integrand,
        n_panels=8,
        rule=QuadratureRule.GAUSS_LEGENDRE_4,
        policy=CalculusPolicy.FTC_SHORT_CIRCUIT,
    )

    info = tape.calculus_op_of(integral.id)
    assert isinstance(info, CalculusNodeInfo)
    assert info.policy == CalculusPolicy.FTC_SHORT_CIRCUIT
    assert "VariableBoundIntegral" in info.kind

    grads, audit = DifferentialTransform.vjp_with_audit(tape, integral)
    assert len(audit) == 1
    assert audit[0].node_id == integral.id

    df_dx = grads.get(x).tolist()[0]
    exact = math.sin(x_val) + x_val * x_val
    assert abs(df_dx - exact) < 1e-5


def test_python_leibniz_variable_bounds_and_parametric_integrand():
    tape = Tape()
    a_v, b_v, th0, th1 = 0.4, 1.6, 2.0, -1.5
    a = tape.leaf(synop.Tensor.from_list([a_v], [1]), requires_grad=True)
    b = tape.leaf(synop.Tensor.from_list([b_v], [1]), requires_grad=True)
    p0 = tape.leaf(synop.Tensor.from_list([th0], [1]), requires_grad=True)
    p1 = tape.leaf(synop.Tensor.from_list([th1], [1]), requires_grad=True)

    def integrand(sub_tape, t, params):
        t0 = sub_tape.scale(params[0], t * t)
        t1 = sub_tape.scale(params[1], math.cos(t))
        return sub_tape.add(t0, t1)

    integral = tape.integrate_variable_bounds(
        a,
        b,
        [p0, p1],
        integrand,
        n_panels=8,
        rule=QuadratureRule.GAUSS_LEGENDRE_4,
        policy=CalculusPolicy.LEIBNIZ_EXACT,
    )

    grads, audit = DifferentialTransform.vjp_with_audit(tape, integral)
    assert len(audit) == 1
    assert audit[0].policy == CalculusPolicy.LEIBNIZ_EXACT

    da = grads.get(a).tolist()[0]
    db = grads.get(b).tolist()[0]
    dp0 = grads.get(p0).tolist()[0]
    dp1 = grads.get(p1).tolist()[0]

    assert abs(da - (-(th0 * a_v * a_v + th1 * math.cos(a_v)))) < 1e-5
    assert abs(db - (th0 * b_v * b_v + th1 * math.cos(b_v))) < 1e-5
    assert abs(dp0 - ((b_v**3 - a_v**3) / 3.0)) < 1e-5
    assert abs(dp1 - (math.sin(b_v) - math.sin(a_v))) < 1e-5


def test_python_leibniz_o1_tape_matches_unroll_tape():
    theta_vals = [0.5, -1.0, 1.5, 2.0]

    def integrand(sub_tape, t, params):
        sq = sub_tape.mul(params[0], params[0])
        p1 = sub_tape.scale(sq, t)
        p2 = sub_tape.scale(params[0], 1.0 - t)
        return sub_tape.add(p1, p2)

    t_leib = Tape()
    th_l = t_leib.leaf(synop.Tensor.from_list(theta_vals, [4]), requires_grad=True)
    out_l = t_leib.integrate_definite(
        [th_l], 0.0, 1.0, integrand, n_panels=6, policy=CalculusPolicy.LEIBNIZ_EXACT
    )
    g_l, audit_l = DifferentialTransform.vjp_with_audit(
        t_leib, out_l, synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [4])
    )

    t_unroll = Tape()
    th_u = t_unroll.leaf(synop.Tensor.from_list(theta_vals, [4]), requires_grad=True)
    out_u = t_unroll.integrate_definite(
        [th_u], 0.0, 1.0, integrand, n_panels=6, policy=CalculusPolicy.UNROLL_TAPE
    )
    g_u = t_unroll.backward(out_u, synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [4]))

    assert len(audit_l) == 1
    assert len(t_leib) < 10 and len(t_unroll) > 80

    vl = g_l.get(th_l).tolist()
    vu = g_u.get(th_u).tolist()
    for a, b in zip(vl, vu):
        assert abs(a - b) < 1e-5


def test_python_ode_solve_rk4_adjoint_o1_and_audit():
    tape = Tape()
    z0_vals = [1.0, -0.5, 2.0, 0.25]
    th_vals = [0.4, -0.3, 0.2, 0.6]
    z0 = tape.leaf(synop.Tensor.from_list(z0_vals, [4]), requires_grad=True)
    theta = tape.leaf(synop.Tensor.from_list(th_vals, [4]), requires_grad=True)

    # dz/dt = theta * z  =>  z(1) = z0 * exp(theta)
    z1 = tape.ode_solve_rk4(
        z0,
        theta,
        0.0,
        1.0,
        lambda z, th, _t: synop.compute.mul(th, z),
        lambda _z, th, az, _t: synop.compute.mul(az, th),
        lambda z, _th, az, _t: synop.compute.mul(az, z),
        steps=20,
        policy=CalculusPolicy.ADJOINT_O1,
    )

    info = tape.calculus_op_of(z1.id)
    assert info is not None
    assert info.policy == CalculusPolicy.ADJOINT_O1
    assert "OdeSolve" in info.kind

    grads, audit = DifferentialTransform.vjp_with_audit(
        tape, z1, synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [4])
    )
    assert len(audit) == 1

    z1_out = z1.tensor().tolist()
    dz0 = grads.get(z0).tolist()
    dth = grads.get(theta).tolist()
    for i in range(4):
        e_th = math.exp(th_vals[i])
        assert abs(z1_out[i] - z0_vals[i] * e_th) < 1e-4
        assert abs(dz0[i] - e_th) < 1e-4
        assert abs(dth[i] - z0_vals[i] * e_th) < 1e-4


def test_python_async_grad_offloader_all_7_optimizers():
    from synop.autograd import AsyncGradOffloader

    w0 = synop.Tensor.from_list([0.5, -0.5, 0.25, -0.25], [2, 2])
    g0 = synop.Tensor.from_list([0.1, -0.2, 0.3, -0.1], [2, 2])
    for opt_name in ["sgd", "adam", "adamw", "lion", "rmsprop", "adagrad", "muon"]:
        off = AsyncGradOffloader([w0], optimizer=opt_name, lr=1e-2)
        assert off.optimizer == opt_name
        off.enqueue_grad(0, g0)
        off.finish_micro_batch()
        updated, step, host_bytes = off.step_host([w0])
        assert step == 1
        assert host_bytes > 0
        assert updated[0].tolist() != w0.tolist()
        if opt_name == "lion":
            # Lion stores 1 moment + grad (8B/param) vs AdamW (12B/param)
            assert host_bytes == 4 * 8


def test_python_sam_and_asam_with_adamw_and_lion():
    from synop.autograd import AdamW, Lion, Sam

    for adaptive, base_ctor in [(False, AdamW), (True, Lion)]:
        w = synop.Tensor.from_list([2.0, -1.5, 1.0, -0.5], [4])
        target = synop.Tensor.from_list([0.2, 0.4, -0.3, 0.1], [4])
        sam = Sam(1, rho=0.05, adaptive=adaptive)
        base = base_ctor([w], lr=0.05)

        for _ in range(35):
            g1 = synop.compute.sub(w, target)
            (w_pert,), norm = sam.first_step([w], [g1])
            assert norm > 0.0 and sam.is_perturbed
            g_adv = synop.compute.sub(w_pert, target)
            (w,) = sam.second_step([w_pert], [g_adv], base)
            assert not sam.is_perturbed

        err = sum((a - b) ** 2 for a, b in zip(w.tolist(), target.tolist()))
        assert err < 1.0
