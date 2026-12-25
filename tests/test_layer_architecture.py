"""Architectural enforcement test for SynOP's 7-layer physical package separation (L0..L6),
strict downward-only DAG imports, zero lower-layer re-inventions, and intact physical compatibility paths.
"""

import ast
import glob
import os
import re
import sys
import tomllib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNOP_DIR = os.path.join(REPO_ROOT, "python", "synop")

LAYER_ORDER = {
    "l0_foundation": 0,
    "l1_hal": 1,
    "l2_compute_io": 2,
    "l3_tensor_math": 3,
    "l4_nn_inspect": 4,
    "l5_domains": 5,
    "l6_system": 6,
}


def test_python_7_layers_and_physical_compat_paths_both_exist():
    for layer_pkg in LAYER_ORDER:
        layer_dir = os.path.join(SYNOP_DIR, layer_pkg)
        assert os.path.isdir(layer_dir), f"Missing layer dir: {layer_pkg}"
        assert os.path.isfile(os.path.join(layer_dir, "__init__.py")), f"Missing {layer_pkg}/__init__.py"
        # Every implementation module inside l0..l6 has a matching physical compatibility file at original path
        for f in sorted(glob.glob(os.path.join(layer_dir, "**", "*.py"), recursive=True)):
            rel = os.path.relpath(f, layer_dir)
            if rel == "__init__.py":
                continue
            compat_path = os.path.join(SYNOP_DIR, rel)
            assert os.path.isfile(compat_path), f"Missing physical compat file for {layer_pkg}/{rel}: {compat_path}"
    # No custom sys.meta_path hook required
    assert not any("Synop" in type(f).__name__ for f in sys.meta_path)


def test_python_strict_downward_layer_dag():
    violations = []
    for layer_pkg, my_lv in LAYER_ORDER.items():
        for path in sorted(glob.glob(os.path.join(SYNOP_DIR, layer_pkg, "**", "*.py"), recursive=True)):
            tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("synop."):
                    targets.append(node.module.split(".")[1])
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("synop."):
                            targets.append(alias.name.split(".")[1])
                for t in targets:
                    if t in LAYER_ORDER and LAYER_ORDER[t] > my_lv:
                        rel = os.path.relpath(path, SYNOP_DIR)
                        violations.append(f"L{my_lv} {rel}:{node.lineno} -> L{LAYER_ORDER[t]} {t}")
    assert violations == [], f"Upward cross-layer Python imports detected: {violations}"


def test_zero_lower_layer_reinventions():
    # 1. Python _nd delegates to L0 PhiloxRng, L0 FloatSpec, L2 _core.fft, L3 _core.tensor.{einsum, contiguous_shape_strides}
    nd_core = open(os.path.join(SYNOP_DIR, "l3_tensor_math", "_nd", "core.py"), encoding="utf-8").read()
    nd_ops = open(os.path.join(SYNOP_DIR, "l3_tensor_math", "_nd", "ops.py"), encoding="utf-8").read()
    nd_rf = open(os.path.join(SYNOP_DIR, "l3_tensor_math", "_nd", "random_fft.py"), encoding="utf-8").read()
    assert "_core.dtype.FloatSpec" in nd_core
    assert "_core.tensor.contiguous_shape_strides" in nd_core
    assert "_core.tensor.einsum" in nd_ops
    assert "_core.dtype.PhiloxRng" in nd_rf
    assert "_core.fft.fft" in nd_rf
    assert "0x9E3779B97F4A7C15" not in nd_rf, "SplitMix64 must not be re-implemented in Python _nd"

    # 2. Rust synop-inspect uses L0 synop_dtype::PhiloxRng & single shared power_iteration_spectral
    we = open(os.path.join(REPO_ROOT, "crates", "synop-inspect", "src", "weight_editor.rs"), encoding="utf-8").read()
    nc = open(os.path.join(REPO_ROOT, "crates", "synop-inspect", "src", "norm_checker", "checker.rs"), encoding="utf-8").read()
    assert "synop_dtype::PhiloxRng" in we
    assert "synop_dtype::PhiloxRng" in nc
    assert "SplitMixRng" not in we
    assert "fn splitmix64" not in nc
    assert "power_iteration_spectral(" in we

    # 3. Rust workspace has 0 unused runtime crate dependencies across all 22 crates
    unused_all = []
    for p in sorted(glob.glob(os.path.join(REPO_ROOT, "crates", "*", "Cargo.toml"))) + [os.path.join(REPO_ROOT, "Cargo.toml")]:
        with open(p, "rb") as fp:
            d = tomllib.load(fp)
        name = d["package"]["name"] if not p.endswith("/SynOP/Cargo.toml") else "synop (root)"
        deps = [k for k in d.get("dependencies", {}) if k.startswith("synop")]
        src_dir = os.path.join(os.path.dirname(p), "src")
        rs_files = glob.glob(os.path.join(src_dir, "**", "*.rs"), recursive=True)
        for dep in deps:
            mod = dep.replace("-", "_")
            if not any(re.search(rf"\b{mod}\b", open(rf, errors="ignore").read()) for rf in rs_files):
                unused_all.append(f"{name} -> {dep}")
    assert unused_all == [], f"Unused runtime Rust dependencies found: {unused_all}"


def test_public_flat_paths_and_canonical_identity():
    import synop
    import synop.nn as nn
    import synop.nn.functional as F
    import synop.linalg as linalg
    import synop.ops._common as ops_common
    import synop.l4_nn_inspect.nn as canon_nn
    import synop.l3_tensor_math.linalg as canon_linalg
    import synop.l3_tensor_math.ops._common as canon_common

    assert nn is canon_nn
    assert linalg is canon_linalg
    assert ops_common is canon_common
    assert hasattr(F, "scaled_dot_product_attention")
    assert hasattr(synop, "audit_model") and hasattr(synop, "WeightEditor")

    # Intentional rejection of PyTorch-style `import synop.autograd` must be preserved
    try:
        import synop.autograd  # noqa: F401
        raise AssertionError("import synop.autograd should raise ImportError")
    except ImportError:
        pass


if __name__ == "__main__":
    test_python_7_layers_and_physical_compat_paths_both_exist()
    test_python_strict_downward_layer_dag()
    test_zero_lower_layer_reinventions()
    test_public_flat_paths_and_canonical_identity()
    print("ALL LAYER ARCHITECTURE, STRICT DAG, DEDUPLICATION & PHYSICAL COMPAT PATH TESTS PASSED!")
