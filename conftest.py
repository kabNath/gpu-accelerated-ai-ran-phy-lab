"""Make the repository root importable for the test suite.

``tests/test_notebook_gate.py`` imports ``scripts.check_notebooks``. Without
this, that import only resolves when the package happens to be installed in
editable mode, which made the suite pass or fail depending on how the
environment was built rather than on the code.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
