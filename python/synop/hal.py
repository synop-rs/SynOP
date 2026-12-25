"""Public compatibility bridge to canonical layer module `synop.l1_hal.hal`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l1_hal.hal')
_sys.modules[__name__] = _mod
