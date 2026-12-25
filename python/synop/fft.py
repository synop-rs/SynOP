"""Public compatibility bridge to canonical layer module `synop.l2_compute_io.fft`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l2_compute_io.fft')
_sys.modules[__name__] = _mod
