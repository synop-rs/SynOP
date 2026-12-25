"""Public compatibility bridge to canonical layer module `synop.l0_foundation.opschema`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l0_foundation.opschema')
_sys.modules[__name__] = _mod
