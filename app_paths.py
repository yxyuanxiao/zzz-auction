"""Keep portable files next to the executable and bundled files read-only."""
from pathlib import Path
import sys


BUNDLE_ROOT = Path(__file__).resolve().parent
APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BUNDLE_ROOT
