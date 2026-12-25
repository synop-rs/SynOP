"""Public compatibility bridge to canonical layer module `synop.l5_domains.translate.ast_ingest`."""

import importlib as _importlib
import sys as _sys

_mod = _importlib.import_module('synop.l5_domains.translate.ast_ingest')
_sys.modules[__name__] = _mod
