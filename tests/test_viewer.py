import argparse
from pathlib import Path
import tempfile
import unittest
import types
from unittest.mock import Mock

from drone_models.viewer import VideoViewer, configure_arguments, discover_videos, format_time


class ViewerStateTests(unittest.TestCase):
    def test_video_discovery_accepts_supported_local_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            for path in (root / "a.mp4", root / "b.MOV", root / "nested/c.mkv", root / "labels.mat"):
                path.touch()
            self.assertEqual([p.name for p in discover_videos(root)], ["a.mp4", "b.MOV", "c.mkv"])
            self.assertEqual(discover_videos(root / "missing"), [])

    def test_command_line_selection(self):
        parser = argparse.ArgumentParser()
        configure_arguments(parser)
        args = parser.parse_args(["--model", "iris-yolov8s", "--video", "clip.mp4", "--conf", "0.4"])
        self.assertEqual(args.model, "iris-yolov8s")
        self.assertEqual(args.video, Path("clip.mp4"))
        self.assertEqual(args.confidence, 0.4)
        self.assertEqual(format_time(65.2), "01:05.2")

    def test_old_generation_events_cannot_change_the_screen(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.generation = 9
        viewer.status_var = Mock()
        for kind in ("status", "loaded", "frame", "error", "eof"):
            viewer._handle_event({"kind": kind, "generation": 8})
        viewer.status_var.set.assert_not_called()

    def invalid_selection_viewer(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.root = Mock()
        viewer.worker = Mock()
        viewer.generation = 3
        viewer.settings_timer = None
        viewer._enable_settings = Mock()
        viewer._enable_transport = Mock()
        viewer._clear_panels = Mock()
        viewer.play_button = Mock()
        viewer.stats_var = Mock()
        viewer.status_var = Mock()
        viewer.video_var = Mock()
        viewer.video_var.get.return_value = "clip"
        viewer.video_paths = {"clip": Path("clip.mp4")}
        viewer._settings = Mock(side_effect=ValueError("Invalid confidence"))
        return viewer

    def test_invalid_new_selection_stops_the_previous_session(self):
        viewer = self.invalid_selection_viewer()
        viewer._load_selection()
        viewer.worker.submit.assert_called_once_with({"kind": "pause", "generation": 3})
        self.assertEqual(viewer.generation, 4)
        self.assertFalse(viewer.ready)
        self.assertFalse(viewer.loading)
        viewer._enable_settings.assert_called_with(True)

    def test_valid_selection_disables_settings_and_submits_new_generation(self):
        viewer = self.invalid_selection_viewer()
        viewer._settings = Mock(return_value={"conf": 0.25, "imgsz": 640, "device": "cpu"})
        viewer.model_var = Mock()
        viewer.model_var.get.return_value = "sapoepsilon-yolo11s"
        viewer.model_note_var = Mock()
        viewer.args = types.SimpleNamespace(weights_dir=Path("models/weights"))
        viewer._load_selection()
        self.assertTrue(viewer.loading)
        viewer._enable_settings.assert_called_with(False)
        submitted = viewer.worker.submit.call_args.args[0]
        self.assertEqual(submitted["kind"], "load")
        self.assertEqual(submitted["generation"], 4)
        self.assertEqual(submitted["video"], "clip.mp4")
        self.assertEqual(submitted["model_id"], "sapoepsilon-yolo11s")
        self.assertFalse(submitted["download"])

    def test_download_button_explicitly_fetches_current_selection(self):
        viewer = self.invalid_selection_viewer()
        viewer._settings = Mock(return_value={"conf": 0.25, "imgsz": 640, "device": "cpu"})
        viewer.model_var, viewer.model_note_var = Mock(), Mock()
        viewer.model_var.get.return_value = "sapoepsilon-yolo11s"
        viewer.args = types.SimpleNamespace(weights_dir=Path("/actual/cache"))
        viewer.loading = False
        viewer._download_model()
        submitted = viewer.worker.submit.call_args.args[0]
        self.assertTrue(submitted["download"])
        self.assertEqual(submitted["weights_dir"], "/actual/cache")
        calls = viewer.worker.submit.call_count
        viewer._download_model()
        self.assertEqual(viewer.worker.submit.call_count, calls)

    def test_fixing_controls_after_error_can_reload(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.settings_timer = "old"
        viewer.ready, viewer.loading = False, False
        viewer._settings = Mock(return_value={"conf": 0.25, "imgsz": 640, "device": "cpu"})
        viewer._load_selection = Mock()
        viewer._apply_settings()
        viewer._load_selection.assert_called_once_with()

    def test_settings_are_disabled_only_during_loading(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.settings_widgets = [Mock(), Mock(), Mock()]
        viewer.download_button = Mock()
        viewer._enable_settings(False)
        for widget in viewer.settings_widgets:
            widget.configure.assert_called_with(state="disabled")
        viewer.download_button.configure.assert_called_with(state="disabled")
        viewer._enable_settings(True)
        viewer.settings_widgets[0].configure.assert_called_with(state="normal")
        viewer.download_button.configure.assert_called_with(state="normal")
        for widget in viewer.settings_widgets[1:]:
            widget.configure.assert_called_with(state="readonly")

    def test_programmatic_slider_update_does_not_submit_seek(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.root = Mock()
        viewer.programmatic_slider, viewer.dragging, viewer.ready = False, False, True
        viewer.last_packet = {"frame_index": 10}
        viewer._slider_changed("10.0")
        viewer.root.after.assert_not_called()
        viewer.programmatic_slider = True
        viewer._slider_changed("12.0")
        viewer.root.after.assert_not_called()

    def test_space_does_not_double_activate_focused_buttons(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer._toggle_play = Mock()
        widget = Mock()
        for name in ("TButton", "TCombobox", "TSpinbox", "TCheckbutton"):
            widget.winfo_class.return_value = name
            self.assertIsNone(viewer._space(types.SimpleNamespace(widget=widget)))
        viewer._toggle_play.assert_not_called()
        widget.winfo_class.return_value = "Canvas"
        self.assertEqual(viewer._space(types.SimpleNamespace(widget=widget)), "break")
        viewer._toggle_play.assert_called_once_with()

    def test_prediction_error_clears_stale_overlay_and_allows_fixing_settings(self):
        viewer = VideoViewer.__new__(VideoViewer)
        viewer.generation = 1
        viewer.last_packet = {"frame_index": 7}
        viewer._enable_settings = Mock()
        viewer._set_playing = Mock()
        viewer._enable_transport = Mock()
        viewer._clear_panels = Mock()
        viewer.stats_var, viewer.status_var = Mock(), Mock()
        viewer._handle_event({"kind": "error", "generation": 1, "message": "unsupported device"})
        self.assertIsNone(viewer.last_packet)
        self.assertFalse(viewer.ready)
        self.assertFalse(viewer.loading)
        viewer._enable_settings.assert_called_with(True)


if __name__ == "__main__":
    unittest.main()
