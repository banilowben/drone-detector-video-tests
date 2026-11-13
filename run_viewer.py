"""Launch the desktop viewer directly from a source checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from drone_models.viewer import main

if __name__ == "__main__":
    raise SystemExit(main(["--video-dir", str(ROOT / "videos/ground_to_air"),
                          "--weights-dir", str(ROOT / "models/weights"), *sys.argv[1:]]))
