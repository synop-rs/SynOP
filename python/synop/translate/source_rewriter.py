"""Public compatibility bridge to canonical layer module `synop.l5_domains.translate.source_rewriter`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l5_domains.translate.source_rewriter')
_sys.modules[__name__] = _mod
