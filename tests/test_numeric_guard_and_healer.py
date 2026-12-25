"""End-to-end verification of:
1. Global & scoped `strict_finite` NaN/Inf guard connected across `synop.ops`, `nn.functional`, and `verify_finite`.
2. `synop.inspect.audit_model` & `synop.inspect.heal_model` detecting and surgically repairing
   NaN, +Inf, -Inf, dead rows, collapsed duplicate rows, and exploding spectral norms —
   while preserving healthy parameters untouched and restoring full Rust `Tape` training convergence!
"""

import numpy as np
import synop
import synop.nn as snn
import synop.inspect as sinspect


def _s(arr):
    return synop.from_dlpack(np.ascontiguousarray(arr))


def test_strict_finite_guards_across_ops_and_verify_finite():
    # Normal op succeeds inside strict_finite
    with synop.strict_finite():
        y = synop.erf(_s(np.array([0.0, 0.5, 1.0], dtype=np.float32)))
        synop.verify_finite(y, "erf_out")

    # Non-finite production is rejected immediately inside strict_finite
    caught = False
    try:
        with synop.strict_finite():
            _ = synop.from_numpy(np.array([1.0, np.nan, 2.0], dtype=np.float32))
    except FloatingPointError:
        caught = True
    assert caught, "strict_finite must reject NaN tensor creation!"

    # verify_finite catches Inf on any tensor
    bad_t = synop.from_numpy(np.array([1.0, np.inf, -np.inf], dtype=np.float32))
    caught_inf = False
    try:
        synop.verify_finite(bad_t, "bad_inf")
    except FloatingPointError:
        caught_inf = True
    assert caught_inf, "verify_finite must reject Inf tensor!"


def test_audit_and_surgical_weight_healer_full_recovery():
    # Build a 2-layer MLP (Linear(4, 6) -> ReLU -> Linear(6, 3))
    model = snn.Sequential(snn.Linear(4, 6), snn.ReLU(), snn.Linear(6, 3))
    params = dict(model.named_parameters())

    # Snapshot layer 2 (healthy) to verify healer leaves healthy layers 100% untouched
    w2_orig = params["2.weight"].data.numpy().copy()

    # Poison layer 0 weight with ALL 4 classes of anomalies:
    # - row 0: healthy
    # - row 1: NaN & +Inf & -Inf
    # - row 2: dead row (all zeros)
    # - row 3: exact duplicate of row 0 (collapsed neuron!)
    # - row 4: exploding value (+500.0)
    w0 = params["0.weight"].data.numpy().copy()
    w0[0] = np.array([0.4, -0.3, 0.2, 0.5], dtype=np.float32)
    w0[1] = np.array([np.nan, np.inf, -np.inf, 0.1], dtype=np.float32)
    w0[2] = np.zeros(4, dtype=np.float32)
    w0[3] = w0[0].copy()
    w0[4] = np.array([500.0, -0.2, 0.1, 0.3], dtype=np.float32)
    params["0.weight"].set_data(_s(w0))

    x = _s(np.array([[1.0, -0.5, 0.2, 0.8], [-0.3, 1.2, -0.7, 0.4]], dtype=np.float32))
    y_cls = synop.Tensor.from_u32_list([0, 2], [2])

    # 1. Audit must detect all anomalies (weights + forward activation NaN/Inf)
    cfg = sinspect.NumericHealthConfig(max_abs_threshold=50.0, max_spectral_norm=6.0, seed=77)
    pre = sinspect.audit_model(model, sample_input=x, config=cfg)
    assert not pre.is_healthy
    assert pre.activation_non_finite > 0
    w0_audit = next(a for a in pre.audits if a.name == "0.weight")
    assert w0_audit.nan_count == 1
    assert w0_audit.pos_inf_count == 1
    assert w0_audit.neg_inf_count == 1
    assert 2 in w0_audit.dead_rows
    assert 3 in w0_audit.collapsed_rows
    assert w0_audit.exploding_count == 1

    # 2. Surgically heal ONLY anomalous parameters
    heal_report = sinspect.heal_model(model, strategy="auto", config=cfg, only_anomalous=True, sample_input=x)
    assert heal_report.fully_recovered, f"Model failed to recover: {heal_report.post_report}"
    assert heal_report.healed_parameter_count == 1  # Only 0.weight was anomalous!
    r0 = heal_report.receipts[0]
    assert r0.name == "0.weight"
    assert r0.healed_non_finite == 3
    assert r0.reinitialized_dead_rows == 1
    assert r0.clamped_exploding == 1
    assert r0.perturbed_collapsed_rows == 1
    assert r0.post_all_finite is True

    # Healthy layer 2 weight must remain bit-exact untouched!
    np.testing.assert_array_equal(params["2.weight"].data.numpy(), w2_orig)

    # 3. Healed model runs forward & trains cleanly under strict_finite with Rust Tape!
    model.train()
    opt = synop.optim.AdamW(model.parameters(), lr=0.05)
    loss_fn = snn.CrossEntropyLoss()
    losses = []
    with synop.strict_finite():
        for _ in range(6):
            opt.zero_grad()
            logits = model(x)
            synop.verify_finite(logits.tensor(), "healed_logits")
            loss = loss_fn(logits, y_cls)
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()
    assert all(np.isfinite(v) for v in losses)
    assert losses[-1] < losses[0], f"Healed model should train & reduce loss, got {losses}"


if __name__ == "__main__":
    test_strict_finite_guards_across_ops_and_verify_finite()
    test_audit_and_surgical_weight_healer_full_recovery()
    print("ALL STRICT_FINITE GUARD + SURGICAL WEIGHT HEALER RECOVERY TESTS PASSED!")
