"""Public package compatibility bridge to canonical layer package `synop.l5_domains.translate`."""

import importlib as _importlib

_mod = _importlib.import_module('synop.l5_domains.translate')
__all__ = list(getattr(_mod, '__all__', []))
for _k in (__all__ or [k for k in dir(_mod) if not k.startswith('_')]):
    globals()[_k] = getattr(_mod, _k)
