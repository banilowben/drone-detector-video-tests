"""Thread-owned video decoding and detection for the desktop viewer.

Only this worker touches VideoCapture or the model. Tkinter consumes events on
its own thread. Control events are reliable; only the newest pending frame is
kept, so rendering cannot accumulate an unbounded image backlog.
"""
from collections import deque
import math
import queue
import threading
import time


class EventMailbox:
    """Queue-like mailbox with reliable controls and one pending video frame."""

    def __init__(self):
        self._condition = threading.Condition()
        self._controls = deque()
        self._frame = None

    def put(self, event):
        with self._condition:
            if event["kind"] == "frame":
                self._frame = event
            else:
                self._controls.append(event)
            self._condition.notify()

    def clear_frame(self):
        with self._condition:
            self._frame = None

    def get(self, block=True, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._controls and self._frame is None:
                if not block:
                    raise queue.Empty
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise queue.Empty
                self._condition.wait(remaining)
            if self._controls:
                return self._controls.popleft()
            event, self._frame = self._frame, None
            return event

    def get_nowait(self):
        return self.get(block=False)

    def empty(self):
        with self._condition:
            return not self._controls and self._frame is None


def _default_capture(path):
    import cv2
    return cv2.VideoCapture(path)


def _default_loader(model_id, weights_dir):
    from . import load_model
    return load_model(model_id, weights_dir=weights_dir)


def _default_weights_fetcher(model_id, weights_dir):
    """Explicitly fetch one model, repairing a bad cache only after validation."""
    from .catalog import ModelError, get_model_spec
    from .weights import fetch_weights, verify_weights, weight_path
    spec = get_model_spec(model_id)
    try:
        return verify_weights(spec, weights_dir)
    except ModelError:
        # A valid cache is never downloaded again. A corrupt existing file is
        # retained until fetch_weights has verified its atomic replacement.
        return fetch_weights(spec, weights_dir, force=weight_path(spec, weights_dir).exists())


def _draw_predictions(frame, detections):
    import cv2
    image = frame.copy()
    height, width = image.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = detection["xyxy"]
        x1, x2 = [min(width - 1, max(0, int(round(x)))) for x in (x1, x2)]
        y1, y2 = [min(height - 1, max(0, int(round(y)))) for y in (y1, y2)]
        color = (70, 230, 100)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_x = min(x1, max(0, width - label_width - 6))
        label_y = min(height - baseline - 2, max(label_height + 4, y1 - 5))
        cv2.rectangle(image, (label_x, label_y - label_height - 3),
                      (min(width - 1, label_x + label_width + 5), label_y + baseline + 2),
                      (25, 35, 30), -1)
        cv2.putText(image, label, (label_x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return image


def _values(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, "tolist") else list(value)


class PlaybackWorker:
    """Background controller. Submit dictionaries; poll ``events`` in the UI.

    ``load`` accepts a monotonically increasing ``generation`` token. Events
    always retain their generation and old inference frames are discarded when
    another load is requested. ``close`` signals shutdown without joining a
    potentially busy inference call on the UI thread.
    """

    def __init__(self, *, model_loader=None, capture_factory=None, renderer=None,
                 weights_fetcher=None):
        self.events = EventMailbox()
        self._commands = queue.Queue()
        self._stop = threading.Event()
        self._generation_lock = threading.Lock()
        self._requested_generation = 0
        self._generation = 0
        self._loader = model_loader or _default_loader
        self._weights_fetcher = weights_fetcher or _default_weights_fetcher
        self._capture_factory = capture_factory or _default_capture
        self._renderer = renderer or _draw_predictions
        self._capture = None
        self._model = None
        self._model_id = None
        self._weights_dir = None
        self._raw = None
        self._playing = False
        self._next_index = 0
        self._current_index = -1
        self._total = 0
        self._fps = 30.0
        self._deadline = 0.0
        self._settings = {"conf": 0.25, "imgsz": 640, "device": "cpu"}
        self._thread = threading.Thread(target=self._run, name="drone-playback", daemon=True)
        self._thread.start()

    def submit(self, command):
        if self._stop.is_set():
            return
        command = dict(command)
        kind = command.get("kind") or command.get("command")
        command["kind"] = kind
        if kind == "load":
            with self._generation_lock:
                generation = command.get("generation", self._requested_generation + 1)
                self._requested_generation = generation
            command["generation"] = generation
            self.events.clear_frame()
        else:
            with self._generation_lock:
                command.setdefault("generation", self._requested_generation)
        self._commands.put(command)

    def close(self):
        self._stop.set()
        self._commands.put({"kind": "shutdown"})

    def wait(self, timeout=None):
        """Drain worker cleanup after the desktop window has already closed."""
        self._thread.join(timeout=timeout)

    def _is_current(self):
        with self._generation_lock:
            return self._generation == self._requested_generation and not self._stop.is_set()

    def _emit(self, kind, **fields):
        if self._is_current():
            self.events.put({"kind": kind, "generation": self._generation, **fields})

    def _release(self):
        self._playing = False
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._model = None
        self._model_id = None
        self._weights_dir = None
        self._raw = None

    def _run(self):
        try:
            while not self._stop.is_set():
                timeout = max(0.0, self._deadline - time.monotonic()) if self._playing else None
                try:
                    command = self._commands.get(timeout=timeout)
                except queue.Empty:
                    try:
                        self._advance()
                    except Exception as error:
                        self._release()
                        self._emit("error", message=str(error))
                    continue
                if command["kind"] == "shutdown":
                    break
                if command["kind"] != "load" and command.get("generation") != self._generation:
                    continue
                try:
                    self._handle(command)
                except Exception as error:
                    self._release()
                    self._emit("error", message=str(error))
        finally:
            self._release()

    def _configure(self, command):
        settings = dict(self._settings)
        for key in settings:
            if key in command:
                settings[key] = command[key]
        settings["conf"] = float(settings["conf"])
        settings["imgsz"] = int(settings["imgsz"])
        if not 0 <= settings["conf"] <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        if settings["imgsz"] < 32 or settings["imgsz"] > 4096:
            raise ValueError("Image size must be between 32 and 4096.")
        if settings["device"] == "auto":
            import torch
            if torch.cuda.is_available():
                settings["device"] = "cuda:0"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                settings["device"] = "mps"
            else:
                settings["device"] = "cpu"
        self._settings = settings

    def _handle(self, command):
        kind = command["kind"]
        if kind == "load":
            self._release()
            self._generation = command["generation"]
            if not self._is_current():
                return
            self._configure(command)
            self._model_id = command["model_id"]
            self._weights_dir = command.get("weights_dir")
            if not self._is_current():
                self._release()
                return
            if command.get("download") is True:
                self._emit("status", message="Downloading and verifying selected model…")
                self._weights_fetcher(self._model_id, self._weights_dir)
                if not self._is_current():
                    self._release()
                    return
            self._emit("status", message="Loading model and video…")
            self._model = self._loader(self._model_id, self._weights_dir)
            if not self._is_current():
                self._release()
                return
            self._capture = self._capture_factory(str(command["video"]))
            if not self._capture.isOpened():
                raise ValueError(f"Cannot open video: {command['video']}")
            # OpenCV public VideoCapture property IDs: FPS=5, FRAME_COUNT=7.
            fps = float(self._capture.get(5))
            self._fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            total = float(self._capture.get(7))
            self._total = max(0, int(total)) if math.isfinite(total) else 0
            self._next_index, self._current_index = 0, -1
            self._emit("loaded", video=str(command["video"]), model_id=command["model_id"],
                       total_frames=self._total, fps_source=self._fps, device=self._settings["device"])
            self._advance()
        elif kind == "play" and self._capture is not None:
            if self._total and self._next_index >= self._total:
                self._seek(0)
            self._playing = True
            self._deadline = time.monotonic()
            self._emit("status", message="Playing", playing=True)
        elif kind == "pause":
            self._playing = False
            self._emit("status", message="Paused", playing=False)
        elif kind == "step" and self._capture is not None:
            self._playing = False
            self._advance()
            self._emit("status", message="Paused", playing=False)
        elif kind == "restart" and self._capture is not None:
            self._seek(0)
        elif kind == "seek" and self._capture is not None:
            self._seek(int(command["frame_index"]))
        elif kind == "settings":
            previous_device = self._settings["device"]
            self._configure(command)
            if self._model is not None and previous_device != self._settings["device"]:
                self._emit("status", message="Changing inference device…")
                # A fresh predictor is needed: Ultralytics caches its backend
                # after the first prediction, including the selected device.
                self._model = self._loader(self._model_id, self._weights_dir)
            if self._raw is not None:
                self._predict(self._raw, self._current_index)
            self._emit("status", message="Playing" if self._playing else "Paused", playing=self._playing)

    def _seek(self, frame_index):
        frame_index = max(0, frame_index)
        if self._total:
            frame_index = min(self._total - 1, frame_index)
        # OpenCV CAP_PROP_POS_FRAMES=1, points at the next frame to decode.
        if not self._capture.set(1, frame_index):
            raise ValueError("This video does not support seeking.")
        self._next_index = frame_index
        self._advance()

    def _advance(self):
        if self._capture is None or not self._is_current():
            self._playing = False
            return
        ok, raw = self._capture.read()
        if not ok:
            self._playing = False
            self._emit("eof", message="End of video", playing=False)
            return
        index = self._next_index
        self._next_index += 1
        self._current_index = index
        self._raw = raw.copy()
        self._predict(self._raw, index)
        self._deadline = max(self._deadline + 1.0 / self._fps, time.monotonic())

    def _predict(self, raw, index):
        start = time.perf_counter()
        results = self._model.predict(raw.copy(), conf=self._settings["conf"],
                                      imgsz=self._settings["imgsz"], device=self._settings["device"],
                                      iou=0.5, rect=False, classes=self._model.drone_class_ids,
                                      verbose=False, save=False)
        detections = []
        result = results[0]
        if result.boxes is not None:
            for xyxy, confidence, class_id in zip(_values(result.boxes.xyxy),
                                                _values(result.boxes.conf), _values(result.boxes.cls)):
                class_id = int(class_id)
                names = result.names
                name = (names.get(class_id, names.get(str(class_id), str(class_id)))
                        if isinstance(names, dict) else names[class_id])
                detections.append({"xyxy": [float(value) for value in xyxy],
                                   "confidence": float(confidence), "class_id": class_id,
                                   "class_name": str(name), "label": "drone"})
        inference_ms = (time.perf_counter() - start) * 1000.0
        if not self._is_current():
            return
        annotated = self._renderer(raw, detections)
        self._emit("frame", raw_bgr=raw.copy(), annotated_bgr=annotated,
                   frame_index=index, total_frames=self._total, fps_source=self._fps,
                   video_time_seconds=index / self._fps, detections=detections,
                   inference_ms=inference_ms, device=self._settings["device"])
