"""Public compatibility bridge to canonical layer module `synop.l6_system.controller`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l6_system.controller')
_sys.modules[__name__] = _mod
