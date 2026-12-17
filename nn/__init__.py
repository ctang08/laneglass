"""RibbonNet training, inference and recorded-drive comparisons."""

import sys
from pathlib import Path

# The shared rendering scripts import their siblings as top-level modules.
RENDERING = Path(__file__).resolve().parents[1] / "rendering"
if str(RENDERING) not in sys.path:
    sys.path.insert(0, str(RENDERING))
