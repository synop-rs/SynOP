"""Public compatibility bridge to canonical layer module `synop.l5_domains.vision`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l5_domains.vision')
_sys.modules[__name__] = _mod
