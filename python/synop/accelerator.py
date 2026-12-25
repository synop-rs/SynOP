"""Public compatibility bridge to canonical layer module `synop.l1_hal.accelerator`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l1_hal.accelerator')
_sys.modules[__name__] = _mod
