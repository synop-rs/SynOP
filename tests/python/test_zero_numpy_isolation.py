"""Verifies zero-NumPy static hygiene and runtime isolation across the entire `python/synop` package."""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_zero_numpy_static_audit() -> None:
    """Every Python source file under `python/synop/**` must have 0 numpy imports and 0 `np.` references."""
    py_files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "python", "synop", "**", "*.py"), recursive=True)
    )
    assert len(py_files) >= 60, f"Expected >=60 python/synop files, found {len(py_files)}"

    for path in py_files:
        with open(path, encoding="utf-8") as fp:
            for lineno, line in enumerate(fp, 1):
                assert not re.search(r"\b(import numpy|from numpy)\b", line), (
                    f"Forbidden numpy import at {path}:{lineno}: {line.strip()}"
                )
                if not line.lstrip().startswith("#"):
                    assert not re.search(r"\bnp\.", line), (
                        f"Forbidden np.* reference at {path}:{lineno}: {line.strip()}"
                    )


def test_zero_numpy_runtime_isolation() -> None:
    """Blocks `numpy` in a clean interpreter and exercises core + L1/L5/L6 APIs end-to-end."""
    script = """
import sys
sys.modules["numpy"] = None

import synop
from synop import Tensor, compute, rl, serve

assert sys.modules.get("numpy") is None

# L1 FP8 + Fused + Group-INT4
w = Tensor.from_list([0.25 * ((i % 7) - 3) for i in range(4 * 32)], [4, 32])
x = Tensor.from_list([0.5 for _ in range(2 * 32)], [2, 32])
w_fp8, w_scale = compute.quantize_fp8_e4m3(w, per_channel=True)
_ = compute.fp8_scaled_linear(x, w_fp8, w_scale)
_ = compute.fused_silu_mul(x, x)
qw, sc, qz = compute.pack_group_int4_weights(w, group_size=32, symmetric=False)
_ = compute.quantized_linear_group_int4(x, qw, sc, group_size=32, qzeros=qz)

# L5 Calibrated Decision, Calibration Metrics, Temperature Scaling & Escalation Gate
scored = serve.score_decision_candidates([2.0, 0.5, -1.0], temperature=1.0)
_ = serve.compute_calibration_metrics([scored["probabilities"]], [0], num_bins=10)
_ = serve.fit_temperature_newton([[2.0, 0.0], [0.0, 2.0]], [0, 1], max_iters=20)
_ = serve.evaluate_escalation_gate(scored["probabilities"])

# L6 RLCD & Masked Surrogates
_ = rl.calibrated_decision_loss([1.2, -0.3, 0.4], 0, rule="hybrid")
_ = rl.rlcd_reward([0.7, 0.2, 0.1], 0, rule="brier")
_ = rl.ppo_clip_loss_masked([-0.5, -0.4], [-0.5, -0.4], [1.0, -1.0], [1, 0])
_ = rl.cispo_loss_masked([-0.5, -0.4], [-0.5, -0.4], [1.0, -1.0], [1, 0])
_ = rl.gspo_loss_masked([-0.5, -0.4], [-0.5, -0.4], [1.0, -1.0], [1, 0], seq_lens=[2])

assert sys.modules.get("numpy") is None
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-numpy subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
