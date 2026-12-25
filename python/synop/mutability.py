"""Public compatibility bridge to canonical layer module `synop.l4_nn_inspect.mutability`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l4_nn_inspect.mutability')
_sys.modules[__name__] = _mod
