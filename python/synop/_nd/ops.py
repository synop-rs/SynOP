"""Public compatibility bridge to canonical layer module `synop.l3_tensor_math._nd.ops`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l3_tensor_math._nd.ops')
_sys.modules[__name__] = _mod
