"""Public compatibility bridge to canonical layer module `synop.l5_domains.three_d`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l5_domains.three_d')
_sys.modules[__name__] = _mod
