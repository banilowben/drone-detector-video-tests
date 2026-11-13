"""The small, versioned catalog is independent of inference dependencies."""
from importlib.resources import files
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


class ModelError(ValueError):
    """An invalid selection, catalog, checkpoint, or model."""


def load_catalog(path=None):
    text = (Path(path).read_text(encoding="utf-8") if path is not None
            else files("drone_models").joinpath("registry.json").read_text(encoding="utf-8"))
    data = json.loads(text)
    if data.get("schema_version") != 1 or not isinstance(data.get("models"), list):
        raise ModelError("Expected a version 1 registry with a models array.")
    catalog = {}
    required = {"id", "name", "architecture", "backend", "task", "source_repo",
                "source_revision", "source_filename", "download_url", "sha256",
                "size_bytes", "asset_name", "drone_class_names"}
    for spec in data["models"]:
        if not required.issubset(spec):
            raise ModelError("Registry model is missing required metadata.")
        model_id = spec["id"]
        if not isinstance(model_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", model_id):
            raise ModelError("Invalid model ID.")
        if model_id in catalog:
            raise ModelError(f"Duplicate model ID: {model_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
            raise ModelError(f"Invalid SHA-256: {model_id}")
        if not re.fullmatch(r"[0-9a-f]{40}", spec["source_revision"]):
            raise ModelError(f"Source revision must be an immutable commit: {model_id}")
        if type(spec["size_bytes"]) is not int or spec["size_bytes"] <= 0:
            raise ModelError(f"Invalid byte count: {model_id}")
        asset = spec["asset_name"]
        if not isinstance(asset, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*\.pt", asset):
            raise ModelError(f"Invalid local checkpoint filename: {model_id}")
        url = urlsplit(spec["download_url"])
        expected = f"/{spec['source_repo']}/resolve/{spec['source_revision']}/{spec['source_filename']}"
        if url.scheme != "https" or url.netloc != "huggingface.co" or url.path != expected or url.query or url.fragment:
            raise ModelError(f"Download URL must match the pinned source: {model_id}")
        names = spec["drone_class_names"]
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ModelError(f"Expected drone class names: {model_id}")
        if spec["backend"] != "ultralytics" or spec["task"] != "detect":
            raise ModelError(f"Unsupported backend/task: {model_id}")
        catalog[model_id] = spec
    return catalog


def get_model_spec(model_id, catalog=None):
    catalog = load_catalog() if catalog is None else catalog
    try:
        return catalog[model_id]
    except KeyError:
        raise ModelError(f"Unknown model {model_id!r}. Available: {', '.join(catalog)}") from None
