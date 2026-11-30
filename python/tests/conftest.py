"""Pytest bootstrap: make ``python/`` importable and locate the compiled ``lob_engine`` module.

Resolution order for ``lob_engine``:
  1. already importable (``pip install .`` puts it in site-packages),
  2. ``$LOB_ENGINE_PATH``,
  3. any CMake dev build at ``build/*/python``.
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.dirname(HERE)
ROOT = os.path.dirname(PYDIR)
if PYDIR not in sys.path:
    sys.path.insert(0, PYDIR)

try:
    import lob_engine  # noqa: F401
except ImportError:
    candidates = [os.environ.get("LOB_ENGINE_PATH", "")] + sorted(
        glob.glob(os.path.join(ROOT, "build", "*", "python"))
    )
    for c in candidates:
        if c and glob.glob(os.path.join(c, "lob_engine*")):
            sys.path.insert(0, c)
            break
    import lob_engine  # noqa: F401  (fail loudly if still missing)
