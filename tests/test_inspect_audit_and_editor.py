"""End-to-end verification of:
1. `strict_finite` & `verify_finite` NaN/Inf boundary guards.
2. Precision detection (`audit_tensor`, `audit_activations` on nested Modules, `audit_grads`, `audit_model`).
3. Explicit deterministic `WeightEditor` operations:
   - `snapshot_weights` / `restore_weights` & automatic rollback on failed `verify_fn`
   - `patch_weights`, `reinit_rows` (kaiming/xavier/orthogonal), `rescale_spectral`
   - `project_out_direction` (exact orthogonal erasure)
   - `rank1_update` (exact edit `W' k == v_target` + exact null-space preservation `W' K_0 == W K_0`)
   - `blend_weights` (`lerp` & `slerp`)
"""

import numpy as np
import synop
import synop.nn as snn
import synop.inspect as sinspect


def _s(arr):
    return synop.from_dlpack(np.ascontiguousarray(arr))


class NestedTestNet(snn.Module):
    """Non-Sequential nested module verifying submodule-level activation auditing."""

    def __init__(self):
        super().__init__()
        self.proj = snn.Linear(4, 6)
        self.act = snn.ReLU()
        self.head = snn.Linear(6, 3)

    def forward(self, x):
        return self.head(self.act(self.proj(x)))


def test_strict_finite_and_verify_finite():
    with synop.strict_finite():
        y = synop.erf(_s(np.array([0.0, 0.5, 1.0], dtype=np.float32)))
        synop.verify_finite(y, "erf_out")

    caught = False
    try:
        with synop.strict_finite():
            _ = synop.from_numpy(np.array([1.0, np.nan, 2.0], dtype=np.float32))
    except FloatingPointError:
        caught = True
    assert caught

    caught_inf = False
    try:
        synop.verify_finite(synop.from_numpy(np.array([1.0, np.inf], dtype=np.float32)), "inf_t")
    except FloatingPointError:
        caught_inf = True
    assert caught_inf


def test_precision_detection_weights_activations_and_grads():
    net = NestedTestNet()
    pmap = dict(net.named_parameters())

    # Inject exact known anomalies into proj.weight (6x4)
    w = pmap["proj.weight"].data.numpy().copy()
    w[0] = np.array([0.4, -0.3, 0.2, 0.5], dtype=np.float32)
    w[1] = np.array([np.nan, np.inf, -np.inf, 0.1], dtype=np.float32)
    w[2] = np.zeros(4, dtype=np.float32)
    w[3] = w[0].copy()
    w[4] = np.array([500.0, -0.2, 0.1, 0.3], dtype=np.float32)
    pmap["proj.weight"].set_data(_s(w))

    x = _s(np.array([[1.0, -0.5, 0.2, 0.8], [-0.3, 1.2, -0.7, 0.4]], dtype=np.float32))
    cfg = sinspect.WeightAuditConfig(max_abs_threshold=50.0, max_spectral_norm=6.0)
    rep = sinspect.audit_model(net, sample_input=x, config=cfg)
    assert not rep.is_clean

    # 1. Exact coordinate-level parameter detection
    pa = next(a for a in rep.param_audits if a.name == "proj.weight")
    assert pa.nan_indices == [4]
    assert pa.inf_indices == [5, 6]
    assert pa.dead_rows == [2]
    assert pa.collapsed_rows == [3]
    assert pa.exploding_indices == [16]
    assert pa.effective_rank > 0.0

    # 2. Nested submodule activation detection catches `proj`'s NaN even though `act` (ReLU) masks it!
    proj_act = next(a for a in rep.activation_audits if a.layer_name == "proj")
    assert proj_act.non_finite_count > 0 and not proj_act.is_clean

    # 3. Explicit editing with WeightEditor fixes EVERY detected coordinate deterministically
    with sinspect.WeightEditor(net) as ed:
        ed.patch("proj.weight", pa.nan_indices + pa.inf_indices, [0.1, -0.2, 0.15])
        ed.patch("proj.weight", pa.exploding_indices, [0.5])
        ed.reinit_rows("proj.weight", pa.dead_rows + pa.collapsed_rows, method="orthogonal", seed=123)
        ed.rescale_spectral("proj.weight", max_sigma=5.0)
    assert not ed.rolled_back and len(ed.receipts) == 4

    post = sinspect.audit_model(net, sample_input=x, config=cfg)
    assert post.is_clean, f"Expected clean model after explicit edits: {post}"

    # 4. Gradient auditing after Rust Tape backward
    net.train()
    out = net(x)
    loss = snn.CrossEntropyLoss()(out, synop.Tensor.from_u32_list([0, 2], [2]))
    loss.backward()
    g_clean = sinspect.audit_grads(net)
    assert g_clean.is_clean
    # Inject NaN into grad and confirm audit_grads catches it
    pmap["head.weight"].grad = _s(np.full((3, 6), np.nan, dtype=np.float32))
    g_bad = sinspect.audit_grads(net)
    assert not g_bad.is_clean and any(a.name == "head.weight" and a.non_finite_count == 18 for a in g_bad.anomalous_grads)


def test_deterministic_weight_programming_operations_and_rollback():
    layer = snn.Linear(4, 3, bias=False)
    pmap = dict(layer.named_parameters())

    # 1. Exact orthogonal direction erasure: W' u == 0
    direction = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float32)
    sinspect.project_out_direction(layer, "weight", direction, axis="input")
    w_erased = pmap["weight"].data.numpy()
    np.testing.assert_allclose(w_erased @ direction, np.zeros(3), atol=1e-5)

    # 2. Null-space constrained Rank-1 closed-form update:
    #    W' k_edit == v_target  AND  W' K_preserve == W K_preserve
    k_preserve = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    k_edit = np.array([0.5, -0.5, 1.0, 0.5], dtype=np.float32)
    v_target = np.array([2.5, -1.5, 0.75], dtype=np.float32)

    w_before = pmap["weight"].data.numpy().copy()
    keep_before = (w_before @ k_preserve.T).copy()
    sinspect.rank1_update(layer, "weight", k_edit, v_target, preserve_keys=k_preserve)
    w_after = pmap["weight"].data.numpy()
    np.testing.assert_allclose(w_after @ k_edit, v_target, atol=1e-4)
    np.testing.assert_allclose(w_after @ k_preserve.T, keep_before, atol=1e-4)

    # 3. Blend weights (lerp & slerp) + snapshot/restore
    snap = sinspect.snapshot_weights(layer)
    other = {"weight": _s(np.ones((3, 4), dtype=np.float32))}
    sinspect.blend_weights(layer, other, alpha=0.5, mode="lerp")
    np.testing.assert_allclose(pmap["weight"].data.numpy(), 0.5 * w_after + 0.5 * np.ones((3, 4)), atol=1e-5)
    sinspect.restore_weights(layer, snap)
    np.testing.assert_array_equal(pmap["weight"].data.numpy(), w_after)

    sinspect.blend_weights(layer, other, alpha=0.5, mode="slerp")
    assert np.all(np.isfinite(pmap["weight"].data.numpy()))
    sinspect.restore_weights(layer, snap)

    # 4. Automatic rollback when verify_fn returns False
    with sinspect.WeightEditor(layer, verify_fn=lambda m: False) as ed:
        ed.patch("weight", [0, 1], [999.0, -999.0])
    assert ed.rolled_back is True
    np.testing.assert_array_equal(pmap["weight"].data.numpy(), w_after)


if __name__ == "__main__":
    test_strict_finite_and_verify_finite()
    test_precision_detection_weights_activations_and_grads()
    test_deterministic_weight_programming_operations_and_rollback()
    print("ALL PRECISION AUDIT (WEIGHT/ACTIVATION/GRAD) + DETERMINISTIC WEIGHT EDITOR TESTS PASSED!")
