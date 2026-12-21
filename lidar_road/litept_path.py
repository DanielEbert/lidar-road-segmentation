"""Make the unmodified LitePT checkout importable. Import this before LitePT modules."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LITEPT = ROOT / "third_party" / "LitePT"

if not (LITEPT / "engines").is_dir():
    raise SystemExit(f"LitePT not found in {LITEPT}. Run scripts/setup_server.sh first.")
# LitePT uses top-level names such as "datasets", so it must come first.
if str(LITEPT) not in sys.path:
    sys.path.insert(0, str(LITEPT))
