"""Public compatibility bridge to canonical layer module `synop.l0_foundation._opschema_generated`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l0_foundation._opschema_generated')
_sys.modules[__name__] = _mod
