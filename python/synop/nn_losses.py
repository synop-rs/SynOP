"""Public compatibility bridge to canonical layer module `synop.l4_nn_inspect.nn_losses`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l4_nn_inspect.nn_losses')
_sys.modules[__name__] = _mod
