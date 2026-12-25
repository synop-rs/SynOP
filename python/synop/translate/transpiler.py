"""Public compatibility bridge to canonical layer module `synop.l5_domains.translate.transpiler`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l5_domains.translate.transpiler')
_sys.modules[__name__] = _mod
