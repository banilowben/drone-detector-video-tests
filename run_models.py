"""Manage pretrained models directly from this source checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from drone_models.__main__ import main as cli_main


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in ("fetch", "verify", "viewer"):
        if not any(arg == "--weights-dir" or arg.startswith("--weights-dir=") for arg in arguments):
            arguments += ["--weights-dir", str(ROOT / "models/weights")]
        if arguments[0] == "viewer" and not any(
                arg == "--video-dir" or arg.startswith("--video-dir=") for arg in arguments):
            arguments += ["--video-dir", str(ROOT / "videos/ground_to_air")]
    return cli_main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
