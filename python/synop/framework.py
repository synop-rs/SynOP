"""Public compatibility bridge to canonical layer module `synop.l6_system.framework`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l6_system.framework')
_sys.modules[__name__] = _mod
