"""Path setup to import official zju3dv/SADL and open_solved_jepa primitives."""

from __future__ import annotations

import sys
from pathlib import Path

JEPA_LAB_ROOT = Path(__file__).resolve().parent.parent
OPEN_SOLVED_SRC = JEPA_LAB_ROOT / "open_solved_jepa" / "src"
SADL_MODEL_DIR = JEPA_LAB_ROOT / "open_solved_jepa" / "third_party" / "SADL" / "src" / "model"

for _p in (str(SADL_MODEL_DIR), str(OPEN_SOLVED_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
