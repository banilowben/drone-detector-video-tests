"""Desktop playback of original video beside live detector predictions."""
import argparse
import json
from pathlib import Path
import queue
import sys

from .catalog import get_model_spec, load_catalog


VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def discover_videos(directory):
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        return []
    return sorted((p.resolve() for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES), key=lambda p: str(p).lower())


def format_time(seconds):
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60):02}:{seconds % 60:04.1f}"


def configure_arguments(parser):
    parser.add_argument("--model", default="sapoepsilon-yolo11s", choices=list(load_catalog()))
    parser.add_argument("--video", type=Path, help="Start with a particular local video")
    parser.add_argument("--video-dir", type=Path, default=Path("videos/ground_to_air"))
    parser.add_argument("--weights-dir", type=Path, default=Path("models/weights"))
    parser.add_argument("--confidence", "--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, choices=(320, 640, 960, 1280), default=640)
    parser.add_argument("--device", choices=("cpu", "auto", "mps", "cuda:0"), default="cpu")


class VideoViewer:
    """All Tk work stays on the calling thread; inference lives in the worker."""

    def __init__(self, root, args, *, worker=None):
        import tkinter as tk
        from tkinter import filedialog, ttk
        from PIL import Image, ImageTk
        from .playback import PlaybackWorker

        self.tk, self.ttk = tk, ttk
        self.Image, self.ImageTk = Image, ImageTk
        self.filedialog, self.root, self.args = filedialog, root, args
        self.worker = worker or PlaybackWorker()
        self.catalog = load_catalog()
        self.generation = 0
        self.ready, self.playing, self.closed = False, False, False
        self.loading = False
        self.last_packet, self.total_frames, self.source_fps = None, 0, 30.0
        self.dragging, self.resume_after_seek, self.programmatic_slider = False, False, False
        self.seek_timer = self.settings_timer = self.resize_timer = None
        self.photo_images = []
        self.video_paths = {}
        self.model_var = tk.StringVar(value=args.model)
        self.video_var = tk.StringVar()
        self.confidence_var = tk.StringVar(value=f"{args.confidence:.2f}")
        self.size_var = tk.StringVar(value=str(args.imgsz))
        self.device_var = tk.StringVar(value=args.device)
        self.boxes_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Choose a video and a pretrained model.")
        self.stats_var = tk.StringVar(value="No frame loaded")
        self.model_note_var = tk.StringVar()
        self.root.title("Drone Detector — Video Viewer")
        self.root.geometry("1360x860")
        self.root.minsize(980, 650)
        self.root.configure(background="#101827")
        self._build()
        self._populate_videos()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<space>", self._space)
        self.root.bind("<Right>", self._right_arrow)
        self.poll_timer = self.root.after(25, self._poll)
        self.root.after(80, self._load_selection)

    def _build(self):
        tk, ttk = self.tk, self.ttk
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#101827")
        style.configure("TLabel", background="#101827", foreground="#e6edf7", font=("Helvetica", 11))
        style.configure("Title.TLabel", font=("Helvetica", 23, "bold"))
        style.configure("Muted.TLabel", foreground="#a6b5cb")
        style.configure("Panel.TLabel", font=("Helvetica", 13, "bold"))
        style.configure("TButton", padding=(13, 8), font=("Helvetica", 11))
        style.configure("TCheckbutton", background="#101827", foreground="#e6edf7")
        style.map("TCheckbutton", background=[("active", "#101827")])
        style.configure("TCombobox", padding=5)
        style.configure("TSpinbox", padding=5)
        style.configure("Horizontal.TScale", background="#101827")
        body = ttk.Frame(self.root, padding=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(4, weight=1)
        ttk.Label(body, text="Drone Detector", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(body, text="Original video and live model predictions", style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(3, 15))

        selectors = ttk.Frame(body)
        selectors.grid(row=2, column=0, sticky="ew")
        selectors.columnconfigure(0, weight=1)
        selectors.columnconfigure(1, weight=2)
        ttk.Label(selectors, text="MODEL").grid(row=0, column=0, sticky="w")
        ttk.Label(selectors, text="VIDEO").grid(row=0, column=1, sticky="w", padx=(15, 0))
        self.model_combo = ttk.Combobox(selectors, textvariable=self.model_var,
                                       values=list(self.catalog), state="readonly", width=29)
        self.model_combo.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        self.model_combo.bind("<<ComboboxSelected>>", self._load_selection)
        self.video_combo = ttk.Combobox(selectors, textvariable=self.video_var, state="readonly", width=58)
        self.video_combo.grid(row=1, column=1, sticky="ew", padx=(15, 10), pady=(5, 0))
        self.video_combo.bind("<<ComboboxSelected>>", self._load_selection)
        ttk.Button(selectors, text="Open video…", command=self._browse).grid(row=1, column=2, pady=(5, 0))
        self.download_button = ttk.Button(selectors, text="Download model", command=self._download_model)
        self.download_button.grid(row=1, column=3, padx=(10, 0), pady=(5, 0))
        ttk.Label(selectors, textvariable=self.model_note_var, style="Muted.TLabel").grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(6, 0))

        settings = ttk.Frame(body)
        settings.grid(row=3, column=0, sticky="ew", pady=(14, 12))
        ttk.Label(settings, text="Confidence").pack(side="left", padx=(0, 7))
        self.confidence_input = ttk.Spinbox(settings, from_=0.01, to=1.0, increment=0.05, width=6,
                                          textvariable=self.confidence_var, command=self._schedule_settings)
        self.confidence_input.pack(side="left", padx=(0, 20))
        self.confidence_input.bind("<Return>", self._schedule_settings)
        self.confidence_input.bind("<FocusOut>", self._schedule_settings)
        ttk.Label(settings, text="Input size").pack(side="left", padx=(0, 7))
        size = ttk.Combobox(settings, textvariable=self.size_var, values=(320, 640, 960, 1280),
                            state="readonly", width=6)
        size.pack(side="left", padx=(0, 20))
        size.bind("<<ComboboxSelected>>", self._schedule_settings)
        ttk.Label(settings, text="Device").pack(side="left", padx=(0, 7))
        device = ttk.Combobox(settings, textvariable=self.device_var, values=("cpu", "auto", "mps", "cuda:0"),
                              state="readonly", width=8)
        device.pack(side="left", padx=(0, 20))
        device.bind("<<ComboboxSelected>>", self._schedule_settings)
        self.settings_widgets = (self.confidence_input, size, device)
        ttk.Checkbutton(settings, text="Show predicted boxes", variable=self.boxes_var,
                        command=self._render).pack(side="right")

        panels = ttk.Frame(body)
        panels.grid(row=4, column=0, sticky="nsew")
        panels.columnconfigure(0, weight=1, uniform="video")
        panels.columnconfigure(1, weight=1, uniform="video")
        panels.rowconfigure(0, weight=1)
        self.canvases = []
        for column, title in enumerate(("Original video", "Model predictions")):
            panel = ttk.Frame(panels)
            panel.grid(row=0, column=column, sticky="nsew", padx=(0, 8) if column == 0 else (8, 0))
            ttk.Label(panel, text=title, style="Panel.TLabel").pack(anchor="w", pady=(0, 7))
            canvas = tk.Canvas(panel, background="#080d15", highlightthickness=1,
                               highlightbackground="#2b384b", width=640, height=512)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", self._schedule_render)
            canvas.bind("<Button-1>", lambda event: event.widget.focus_set())
            self.canvases.append(canvas)
        self._clear_panels("Loading video…")

        self.seek = ttk.Scale(body, from_=0, to=1, orient="horizontal", command=self._slider_changed)
        self.seek.grid(row=5, column=0, sticky="ew", pady=(14, 8))
        self.seek.bind("<ButtonPress-1>", self._begin_seek)
        self.seek.bind("<ButtonRelease-1>", self._end_seek)
        transport = ttk.Frame(body)
        transport.grid(row=6, column=0, sticky="ew")
        self.play_button = ttk.Button(transport, text="Play", command=self._toggle_play)
        self.play_button.pack(side="left")
        self.step_button = ttk.Button(transport, text="Next frame", command=self._step)
        self.step_button.pack(side="left", padx=8)
        self.restart_button = ttk.Button(transport, text="Restart", command=self._restart)
        self.restart_button.pack(side="left")
        ttk.Label(transport, textvariable=self.stats_var, style="Muted.TLabel").pack(side="right")
        ttk.Label(body, textvariable=self.status_var, wraplength=1200).grid(
            row=7, column=0, sticky="w", pady=(12, 5))
        ttk.Label(body, text="Boxes are model predictions. Original files stay unchanged. Playback speed depends on inference time.",
                  style="Muted.TLabel").grid(row=8, column=0, sticky="w")
        self._enable_transport(False)

    def _populate_videos(self):
        paths = discover_videos(self.args.video_dir)
        initial = self.args.video.expanduser().resolve() if self.args.video else None
        if initial and initial not in paths:
            paths.insert(0, initial)
        details = {}
        manifest = self.args.video_dir / "manifest.json"
        if manifest.is_file():
            try:
                for clip in json.loads(manifest.read_text())["clips"]:
                    details[clip["id"]] = f"{clip['distance_bin']} · {clip['drone_type']}"
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for path in paths:
            label = path.name + (f"  |  {details[path.stem]}" if path.stem in details else "")
            if label in self.video_paths:
                label = str(path)
            self.video_paths[label] = path
        self.video_combo.configure(values=list(self.video_paths))
        if paths:
            initial = initial or next((p for p in paths if p.name == "V_DRONE_040.mp4"), paths[0])
            self.video_var.set(next(label for label, path in self.video_paths.items() if path == initial))

    def _browse(self):
        filename = self.filedialog.askopenfilename(title="Open a prerecorded video", filetypes=[
            ("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v *.webm"), ("All files", "*")])
        if filename:
            path = Path(filename).resolve()
            label = str(path)
            self.video_paths[label] = path
            self.video_combo.configure(values=list(self.video_paths))
            self.video_var.set(label)
            self._load_selection()

    def _settings(self):
        confidence = float(self.confidence_var.get())
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        return {"conf": confidence, "imgsz": int(self.size_var.get()), "device": self.device_var.get()}

    def _download_model(self):
        if not self.loading:
            self._load_selection(download=True)

    def _load_selection(self, event=None, *, download=False):
        # Stop the previous session even when the new controls contain an error.
        self._send("pause")
        if self.settings_timer:
            self.root.after_cancel(self.settings_timer)
            self.settings_timer = None
        self.generation += 1
        self.loading = False
        self._enable_settings(True)
        self.ready, self.playing, self.last_packet = False, False, None
        self._enable_transport(False)
        self.play_button.configure(text="Play")
        self.stats_var.set("Loading…")
        self._clear_panels("Loading original video and predictions…")
        video = self.video_paths.get(self.video_var.get())
        if video is None:
            self.status_var.set("No video found. Select Open video… to choose a local file.")
            self._clear_panels("Choose a video")
            return
        try:
            settings = self._settings()
            spec = get_model_spec(self.model_var.get())
        except ValueError as error:
            self.status_var.set(str(error))
            return
        self.model_note_var.set(f"{spec['architecture']}  ·  {spec['size_bytes']/1_000_000:.2f} MB  ·  {spec['license']}")
        self.status_var.set(f"{'Downloading' if download else 'Loading'} {spec['id']} and {video.name}…")
        self.loading = True
        self._enable_settings(False)
        self.worker.submit({"kind": "load", "generation": self.generation, "video": str(video),
                            "model_id": spec["id"], "weights_dir": str(self.args.weights_dir),
                            "download": download, **settings})

    def _send(self, kind, **values):
        self.worker.submit({"kind": kind, "generation": self.generation, **values})

    def _enable_transport(self, enabled):
        state = "normal" if enabled else "disabled"
        for widget in (self.play_button, self.step_button, self.restart_button, self.seek):
            widget.configure(state=state)

    def _enable_settings(self, enabled):
        self.download_button.configure(state="normal" if enabled else "disabled")
        for index, widget in enumerate(self.settings_widgets):
            state = ("normal" if index == 0 else "readonly") if enabled else "disabled"
            widget.configure(state=state)

    def _set_playing(self, playing):
        self.playing = playing
        self.play_button.configure(text="Pause" if playing else "Play")

    def _toggle_play(self):
        if self.ready:
            self._send("pause" if self.playing else "play")
            self._set_playing(not self.playing)

    def _step(self):
        if self.ready:
            self._set_playing(False)
            self._send("step")

    def _restart(self):
        if self.ready:
            self._send("restart")

    def _space(self, event):
        if event.widget.winfo_class() not in ("TCombobox", "TSpinbox", "TEntry", "Entry", "TButton", "TCheckbutton"):
            self._toggle_play()
            return "break"

    def _right_arrow(self, event):
        if event.widget in self.canvases or event.widget == self.root:
            self._step()
            return "break"

    def _schedule_settings(self, event=None):
        if self.settings_timer:
            self.root.after_cancel(self.settings_timer)
        self.settings_timer = self.root.after(180, self._apply_settings)

    def _apply_settings(self):
        self.settings_timer = None
        try:
            settings = self._settings()
        except ValueError as error:
            self.status_var.set(str(error))
            return
        if self.ready:
            self._send("settings", **settings)
            self.status_var.set("Updating predictions with the selected settings…")
        elif not self.loading:
            self._load_selection()

    def _begin_seek(self, event):
        self.dragging = True
        self.resume_after_seek = self.playing
        if self.ready:
            self._send("pause")
            self._set_playing(False)

    def _end_seek(self, event):
        self.dragging = False
        if self.seek_timer:
            self.root.after_cancel(self.seek_timer)
            self.seek_timer = None
        if self.ready:
            self._send("seek", frame_index=round(self.seek.get()))
            if self.resume_after_seek:
                self._send("play")
                self._set_playing(True)

    def _slider_changed(self, value):
        if self.programmatic_slider or self.dragging or not self.ready:
            return
        if self.last_packet is not None and round(float(value)) == self.last_packet["frame_index"]:
            return
        if self.seek_timer:
            self.root.after_cancel(self.seek_timer)
        self.seek_timer = self.root.after(100, self._keyboard_seek)

    def _keyboard_seek(self):
        self.seek_timer = None
        if self.ready:
            self._send("seek", frame_index=round(self.seek.get()))

    def _poll(self):
        if self.closed:
            return
        for _ in range(50):
            try:
                event = self.worker.events.get_nowait()
            except queue.Empty:
                break
            self._handle_event(event)
        self.poll_timer = self.root.after(25, self._poll)

    def _handle_event(self, event):
        if event.get("generation") != self.generation:
            return
        kind = event["kind"]
        if kind == "loaded":
            self.loading = False
            self._enable_settings(True)
            self.total_frames = event["total_frames"]
            self.source_fps = event["fps_source"]
            self.seek.configure(to=max(1, self.total_frames - 1))
            self.ready = True
            self._enable_transport(True)
            self.status_var.set(f"{Path(event['video']).name}  ·  {event['model_id']}  ·  {event['device']}  ·  Paused")
        elif kind == "frame":
            if self.dragging:
                return
            self.last_packet = event
            self.programmatic_slider = True
            self.seek.set(event["frame_index"])
            self.programmatic_slider = False
            duration = self.total_frames / self.source_fps if self.source_fps else 0
            self.stats_var.set(f"{format_time(event['video_time_seconds'])} / {format_time(duration)}  ·  "
                               f"Frame {event['frame_index']+1}/{self.total_frames or '?'}  ·  "
                               f"{len(event['detections'])} boxes  ·  {event['inference_ms']:.0f} ms inference")
            self._render()
        elif kind == "status":
            self.status_var.set(event["message"])
            if "playing" in event:
                self._set_playing(event["playing"])
        elif kind == "eof":
            self._set_playing(False)
            self.status_var.set("End of video. Press Play to replay, Restart, or select another video/model.")
        elif kind == "error":
            self.loading = False
            self._enable_settings(True)
            self.ready = False
            self.last_packet = None
            self._set_playing(False)
            self._enable_transport(False)
            self._clear_panels("Unable to run predictions. See the error below.")
            self.stats_var.set("No predictions")
            self.status_var.set("Error: " + event["message"])

    def _clear_panels(self, text):
        self.photo_images.clear()
        for canvas in self.canvases:
            canvas.delete("all")
            canvas.create_text(max(160, canvas.winfo_width() // 2), max(120, canvas.winfo_height() // 2),
                               text=text, fill="#a6b5cb", font=("Helvetica", 13), width=420)

    def _schedule_render(self, event=None):
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after(60, self._render)

    def _render(self):
        self.resize_timer = None
        if self.closed or self.last_packet is None:
            return
        images = [self.last_packet["raw_bgr"], self.last_packet["annotated_bgr"] if self.boxes_var.get()
                  else self.last_packet["raw_bgr"]]
        photos = []
        for canvas, bgr in zip(self.canvases, images):
            image = self.Image.fromarray(bgr[:, :, ::-1].copy())
            image.thumbnail((max(16, canvas.winfo_width() - 4), max(16, canvas.winfo_height() - 4)),
                            self.Image.Resampling.LANCZOS)
            photo = self.ImageTk.PhotoImage(image, master=self.root)
            photos.append(photo)
            canvas.delete("all")
            canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2, image=photo)
        self.photo_images = photos

    def close(self):
        self.closed = True
        self.worker.close()
        for timer in (self.poll_timer, self.seek_timer, self.settings_timer, self.resize_timer):
            if timer:
                self.root.after_cancel(timer)
        self.root.destroy()


def launch(args):
    if not 0 <= args.confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")
    try:
        import tkinter as tk
        from PIL import ImageTk  # Fail clearly before opening a half-built window.
    except ImportError as error:
        raise ValueError("The viewer needs Tkinter and Pillow. Install the inference extra and use a Python build with Tk support.") from error
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise ValueError(f"Cannot open a desktop window: {error}") from error
    viewer = VideoViewer(root, args)
    try:
        root.mainloop()
    finally:
        viewer.worker.close()
        # The window is closed before waiting for an in-flight prediction to
        # finish, avoiding interpreter shutdown in the middle of PyTorch work.
        viewer.worker.wait()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configure_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return launch(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
