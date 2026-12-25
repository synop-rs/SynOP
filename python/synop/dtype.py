"""Public compatibility bridge to canonical layer module `synop.l0_foundation.dtype`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l0_foundation.dtype')
_sys.modules[__name__] = _mod
