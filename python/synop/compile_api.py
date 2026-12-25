"""Public compatibility bridge to canonical layer module `synop.l3_tensor_math.compile_api`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l3_tensor_math.compile_api')
_sys.modules[__name__] = _mod
