"""Select an actual drone-trained model by ID, with no implicit downloads."""
from .catalog import ModelError, get_model_spec, load_catalog
from .weights import fetch_weights, verify_weights

__all__ = ["ModelError", "load_catalog", "get_model_spec", "fetch_weights", "verify_weights", "load_model"]


def load_model(model_id, weights_dir=None):
    """Return an Ultralytics YOLO model after validating bytes, task and classes.

    ``drone_model_id`` and ``drone_class_ids`` describe the selected detector.
    Predictions retain the checkpoint's original class names and IDs.
    """
    spec = get_model_spec(model_id)
    path = verify_weights(spec, weights_dir)
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ModelError("Install inference dependencies: python -m pip install -e '.[inference]'") from error
    model = YOLO(str(path))
    if model.task != spec["task"]:
        raise ModelError(f"Unexpected model task: {model.task!r}; expected {spec['task']!r}.")
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    normalized = {int(class_id): str(name).strip().lower() for class_id, name in items}
    expected = {name.strip().lower() for name in spec["drone_class_names"]}
    if set(normalized.values()) != expected:
        raise ModelError(f"Unexpected classes for {model_id}: {normalized}; expected {sorted(expected)}.")
    model.drone_model_id = model_id
    model.drone_class_ids = sorted(normalized)
    return model
