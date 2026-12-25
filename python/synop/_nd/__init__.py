"""Public package compatibility bridge to canonical layer package `synop.l3_tensor_math._nd`."""

import importlib as _importlib

_mod = _importlib.import_module('synop.l3_tensor_math._nd')
__all__ = list(getattr(_mod, '__all__', []))
for _k in (__all__ or [k for k in dir(_mod) if not k.startswith('_')]):
    globals()[_k] = getattr(_mod, _k)
