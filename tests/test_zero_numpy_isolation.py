"""Verifies that the entire `python/synop` package has ZERO `import numpy` statements
and executes creation, math, linalg, special, FFT, NN, losses, optim, data, and
WeightAuditor/WeightEditor end-to-end with `sys.modules['numpy'] = None`.
"""

import glob
import os
import re
import sys

# 1. Static audit: 0 numpy imports and 0 `np.` code references across python/synop/**
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_FILES = sorted(glob.glob(os.path.join(REPO_ROOT, "python", "synop", "**", "*.py"), recursive=True))
assert len(PY_FILES) >= 60, f"Expected >=60 python/synop files, found {len(PY_FILES)}"

for path in PY_FILES:
    with open(path, encoding="utf-8") as fp:
        for lineno, line in enumerate(fp, 1):
            assert not re.search(r"\b(import numpy|from numpy)\b", line), (
                f"Forbidden numpy import at {path}:{lineno}: {line.strip()}"
            )
            if not line.lstrip().startswith("#"):
                assert not re.search(r"\bnp\.", line), (
                    f"Forbidden np.* reference at {path}:{lineno}: {line.strip()}"
                )

# 2. Runtime isolation: physically block numpy before importing synop
sys.modules["numpy"] = None  # type: ignore[assignment]

import synop
import synop.nn as nn
import synop.nn.functional as F

assert sys.modules.get("numpy") is None, "numpy was imported on `import synop`"

synop.manual_seed(123)
x = synop.randn(4, 8)
a = synop.randn(4, 4)

# Creation, special, FFT, einsum, linalg
_ = synop.zeros((2, 3)) + synop.ones((2, 3)) + synop.full((2, 3), 2.5)
_ = synop.arange(0, 10, 2)
_ = synop.linspace(0.0, 1.0, 5)
_ = synop.erf(x) + synop.erfc(x) + synop.lgamma(x.abs() + 1.0) + synop.digamma(x.abs() + 1.0)
_ = synop.special.expit(x) + synop.special.ndtr(x)
_ = synop.special.logsumexp(x, dim=-1)
_ = synop.fftn(x)
_ = synop.einsum("ij,jk->ik", [a, a])
_ = synop.linalg.svd(a)
_ = synop.linalg.qr(a)
_ = synop.matrix_power(a, 3)
_ = synop.lu_factor(a)
_ = synop.lstsq(synop.randn(6, 3), synop.randn(6, 2))
_ = synop.svdvals(a)
_ = synop.eigvals(a)

# NN, functional, losses, optim, data
m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
out = m(x)
loss = nn.MSELoss()(out, synop.zeros((4, 4)))
_ = nn.CosineSimilarity(dim=-1)(x, x)
_ = nn.CosineEmbeddingLoss()(x, x, synop.ones((4,)))
_ = F.scaled_dot_product_attention(synop.randn(1, 2, 4, 8), synop.randn(1, 2, 4, 8), synop.randn(1, 2, 4, 8))
opt = synop.optim.Adamax(m.parameters(), lr=1e-2)
opt.step()
ds = synop.data.TensorDataset(x, synop.zeros((4, 4)))
dl = synop.data.DataLoader(ds, batch_size=2, shuffle=True)
assert len(list(dl)) == 2

# Precision Audit & Deterministic WeightEditor
rep = synop.audit_model(m, sample_input=x)
assert rep.is_clean
with synop.WeightEditor(m) as ed:
    ed.rescale_spectral("0.weight", max_sigma=5.0)
    ed.project_out_direction("0.weight", [1.0] + [0.0] * 7)
    ed.rank1_update("0.weight", [1.0] + [0.0] * 7, [0.5] * 16)

assert sys.modules.get("numpy") is None, "numpy was unexpectedly imported during execution!"
print(f"ALL ZERO-NUMPY ISOLATION & STATIC AUDIT CHECKS PASSED ({len(PY_FILES)} files, 0 numpy imports)!")
