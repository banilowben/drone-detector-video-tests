"""Download pinned weights atomically, checking both length and SHA-256."""
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from .catalog import ModelError


def weight_path(spec, weights_dir=None):
    return Path(weights_dir or "models/weights") / spec["asset_name"]


def verify_weights(spec, weights_dir=None):
    path = weight_path(spec, weights_dir)
    if not path.is_file():
        raise ModelError(f"Missing {path}. Run: python -m drone_models fetch {spec['id']}")
    if path.stat().st_size != spec["size_bytes"]:
        raise ModelError(f"Size mismatch for {path}; fetch with --force to replace it.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ModelError(f"SHA-256 mismatch for {path}; fetch with --force to replace it.")
    return path


def fetch_weights(spec, weights_dir=None, *, force=False):
    path = weight_path(spec, weights_dir)
    if path.exists() and not force:
        return verify_weights(spec, weights_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest, count = hashlib.sha256(), 0
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            request = Request(spec["download_url"], headers={"User-Agent": "drone-detector-video-tests/0.1"})
            with urlopen(request, timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > spec["size_bytes"]:
                        raise ModelError(f"Download exceeds expected size: {spec['id']}")
                    digest.update(chunk)
                    output.write(chunk)
        if count != spec["size_bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ModelError(f"Downloaded checkpoint failed integrity verification: {spec['id']}")
        os.replace(temporary, path)
        temporary = None
        return path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
