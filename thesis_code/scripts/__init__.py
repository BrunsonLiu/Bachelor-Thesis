"""CLI scripts for thesis experiments.

Importing this package adds the thesis_code root to sys.path,
so scripts can use bare ``from config import ...`` imports regardless
of the working directory.
"""

import sys
import os

_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)
