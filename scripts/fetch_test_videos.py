"""Restore or verify the curated original test clips and their annotation files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
COLLECTION = REPOSITORY_ROOT / "videos" / "ground_to_air"


def matches(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == item["sha256"]


def collect(*, verify_only=False):
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    prefix = f"https://raw.githubusercontent.com/{manifest['source_repository']}/{manifest['source_commit']}/"
    verified = 0
    for clip in manifest["clips"]:
        for kind in ("video", "ground_truth"):
            item = clip[kind]
            path = COLLECTION / item["local_path"]
            if not path.resolve().is_relative_to(COLLECTION.resolve()):
                raise ValueError("Manifest path leaves the collection folder")
            if item["url"] != prefix + item["path"]:
                raise ValueError("Source URL is not pinned to the manifest source")
            if not matches(path, item):
                if verify_only:
                    raise ValueError(f"Missing or corrupt file: {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
                        temporary = Path(output.name)
                        request = Request(item["url"], headers={"User-Agent": "drone-detector-video-tests/0.1"})
                        count = 0
                        with urlopen(request, timeout=60) as response:
                            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                                count += len(chunk)
                                if count > item["size"]:
                                    raise ValueError(f"Unexpected source size: {clip['id']}")
                                output.write(chunk)
                    if not matches(temporary, item):
                        raise ValueError(f"Source checksum mismatch: {clip['id']} {kind}")
                    os.replace(temporary, path)
                    temporary = None
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            verified += 1
            print(f"verified {item['local_path']}", flush=True)
    print(f"Verified {len(manifest['clips'])} videos and {verified - len(manifest['clips'])} ground-truth files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    collect(verify_only=parser.parse_args().verify_only)
