"""Route-conditioned ribbon models and shared data preparation."""

import sys
from pathlib import Path

# The shared rendering scripts import their siblings as top-level modules.
RENDERING = Path(__file__).resolve().parents[1] / "rendering"
if str(RENDERING) not in sys.path:
    sys.path.insert(0, str(RENDERING))

# The optional 0.0 archive has a dotted folder name. Keep its original
# nn.train_ribbon and nn.ribbon_predict imports local to this package.
_archive = Path(__file__).with_name("0.0")
if _archive.is_dir():
    __path__.append(str(_archive))
