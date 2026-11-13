"""Download pinned weights atomically, checking both length and SHA-256."""
import hashlib
import os
from pathlib import Path
import shlex
import ssl
import sys
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

from .catalog import ModelError


def weight_path(spec, weights_dir=None):
    return Path(weights_dir or "models/weights").expanduser() / spec["asset_name"]


def fetch_command(spec, weights_dir=None, *, force=False):
    """Use this interpreter and the same cache, including in an uninstalled checkout."""
    launcher = Path(__file__).resolve().parents[2] / "run_models.py"
    command = [sys.executable]
    command += [str(launcher)] if launcher.is_file() else ["-m", "drone_models"]
    command += ["fetch", spec["id"], "--weights-dir", str(weight_path(spec, weights_dir).parent.resolve())]
    if force:
        command.append("--force")
    return shlex.join(command)


def download_context():
    """Keep system roots and add Mozilla roots for Python builds without a CA store."""
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    return context


def verify_weights(spec, weights_dir=None):
    path = weight_path(spec, weights_dir)
    if not path.is_file():
        raise ModelError(f"Missing {path}. Click Download model in the viewer, or run: {fetch_command(spec, weights_dir)}")
    if path.stat().st_size != spec["size_bytes"]:
        raise ModelError(f"Size mismatch for {path}. Click Download model to repair it, or run: {fetch_command(spec, weights_dir, force=True)}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ModelError(f"SHA-256 mismatch for {path}. Click Download model to repair it, or run: {fetch_command(spec, weights_dir, force=True)}")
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
            with urlopen(request, timeout=60, context=download_context()) as response:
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
    except URLError as error:
        hint = "Check your internet connection and retry."
        if isinstance(error.reason, ssl.SSLCertVerificationError):
            hint = f"Update trusted certificates with: {shlex.join([sys.executable, '-m', 'pip', 'install', '--upgrade', 'certifi'])}"
        raise ModelError(f"Could not download {spec['id']}: {error.reason}. {hint}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
