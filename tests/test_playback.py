"""Controller tests use injected stand-ins, requiring no ML or display server."""
import queue
import threading
import time
import types
import unittest

from drone_models.playback import EventMailbox, PlaybackWorker


class FakeFrame:
    shape = (16, 16, 3)

    def __init__(self, value):
        self.value = value

    def copy(self):
        return FakeFrame(self.value)


class FakeCapture:
    def __init__(self, *, length=5, opened=True):
        self.length = length
        self.opened = opened
        self.position = 0
        self.released = False
        self.thread_ids = []

    def record(self):
        self.thread_ids.append(threading.get_ident())

    def isOpened(self):
        self.record()
        return self.opened

    def get(self, prop):
        self.record()
        return {5: 100.0, 7: self.length}.get(prop, 0)

    def read(self):
        self.record()
        if self.position >= self.length:
            return False, None
        frame = FakeFrame(self.position)
        self.position += 1
        return True, frame

    def set(self, prop, value):
        self.record()
        self.position = int(value)
        return True

    def release(self):
        self.record()
        self.released = True


class FakeModel:
    drone_class_ids = [0]

    def __init__(self, *, mutate=False, entered=None, unblock=None):
        self.calls = []
        self.mutate = mutate
        self.entered = entered
        self.unblock = unblock

    def predict(self, frame, **kwargs):
        self.calls.append((frame.value, kwargs, threading.get_ident()))
        if self.entered is not None:
            self.entered.set()
            if not self.unblock.wait(3):
                raise RuntimeError("Test prediction was not unblocked")
        if self.mutate:
            frame.value = -999
        boxes = types.SimpleNamespace(xyxy=[[1, 2, 6, 7]], conf=[0.8], cls=[0])
        return [types.SimpleNamespace(boxes=boxes, names={0: "drone"})]


class PlaybackTests(unittest.TestCase):
    def worker(self, *, model=None, capture=None, loader=None):
        model = model or FakeModel()
        capture = capture or FakeCapture()
        worker = PlaybackWorker(
            model_loader=loader or (lambda model_id, weights_dir: model),
            capture_factory=lambda path: capture,
            renderer=lambda frame, detections: FakeFrame((frame.value, len(detections))),
        )
        self.addCleanup(self.stop, worker)
        return worker, model, capture

    @staticmethod
    def stop(worker):
        worker.close()
        worker._thread.join(timeout=3)

    def event(self, worker, kind, generation=1, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            event = worker.events.get(timeout=max(0.001, deadline - time.monotonic()))
            if event["generation"] == generation and event["kind"] == "error" and kind != "error":
                self.fail(event["message"])
            if event["kind"] == kind and event["generation"] == generation:
                return event
        self.fail(f"No {kind} event for generation {generation}")

    def load(self, worker, **kwargs):
        worker.submit({"kind": "load", "generation": 1, "video": "clip.mp4",
                       "model_id": "test-drone", "device": "cpu", **kwargs})
        return self.event(worker, "frame")

    def test_mailbox_keeps_controls_and_latest_frame(self):
        mailbox = EventMailbox()
        mailbox.put({"kind": "status", "message": "a"})
        mailbox.put({"kind": "frame", "frame_index": 0})
        mailbox.put({"kind": "frame", "frame_index": 1})
        mailbox.put({"kind": "error", "message": "b"})
        self.assertEqual(mailbox.get_nowait()["message"], "a")
        self.assertEqual(mailbox.get_nowait()["message"], "b")
        self.assertEqual(mailbox.get_nowait()["frame_index"], 1)
        with self.assertRaises(queue.Empty):
            mailbox.get_nowait()

    def test_load_previews_raw_and_predicted_frame_without_mutation(self):
        worker, model, capture = self.worker(model=FakeModel(mutate=True))
        frame = self.load(worker, conf=0.4, imgsz=960)
        self.assertEqual(frame["frame_index"], 0)
        self.assertEqual(frame["raw_bgr"].value, 0)
        self.assertEqual(frame["annotated_bgr"].value, (0, 1))
        self.assertEqual(frame["detections"][0]["xyxy"], [1.0, 2.0, 6.0, 7.0])
        self.assertEqual(frame["detections"][0]["label"], "drone")
        self.assertEqual(model.calls[0][1]["conf"], 0.4)
        self.assertEqual(model.calls[0][1]["imgsz"], 960)
        self.assertEqual(model.calls[0][1]["device"], "cpu")
        self.assertEqual(model.calls[0][1]["classes"], [0])
        self.assertFalse(model.calls[0][1]["save"])
        self.assertEqual(capture.position, 1)

    def test_step_seek_restart_and_thread_ownership(self):
        worker, model, capture = self.worker()
        self.load(worker)
        worker.submit({"kind": "step"})
        self.assertEqual(self.event(worker, "frame")["frame_index"], 1)
        worker.submit({"kind": "seek", "frame_index": 4})
        self.assertEqual(self.event(worker, "frame")["frame_index"], 4)
        worker.submit({"kind": "restart"})
        self.assertEqual(self.event(worker, "frame")["frame_index"], 0)
        self.assertEqual(len(set(capture.thread_ids)), 1)
        self.assertNotEqual(capture.thread_ids[0], threading.get_ident())
        self.assertEqual({c[2] for c in model.calls}, set(capture.thread_ids))

    def test_play_processes_every_frame_and_stops_at_eof(self):
        worker, model, capture = self.worker()
        self.load(worker)
        worker.submit({"kind": "play"})
        end = self.event(worker, "eof")
        self.assertFalse(end["playing"])
        self.assertEqual([call[0] for call in model.calls], list(range(capture.length)))

    def test_new_load_discards_in_flight_old_generation(self):
        entered, unblock = threading.Event(), threading.Event()
        old_model = FakeModel(entered=entered, unblock=unblock)
        new_model = FakeModel()
        old_capture, new_capture = FakeCapture(), FakeCapture()
        captures = iter([old_capture, new_capture])
        worker = PlaybackWorker(
            model_loader=lambda model_id, weights_dir: old_model if model_id == "old" else new_model,
            capture_factory=lambda path: next(captures),
            renderer=lambda frame, detections: frame.copy(),
        )
        self.addCleanup(self.stop, worker)
        self.addCleanup(unblock.set)
        worker.submit({"kind": "load", "generation": 1, "model_id": "old", "video": "old.mp4"})
        self.assertTrue(entered.wait(2))
        worker.submit({"kind": "load", "generation": 2, "model_id": "new", "video": "new.mp4"})
        unblock.set()
        frame = self.event(worker, "frame", generation=2)
        self.assertEqual(frame["generation"], 2)
        self.assertTrue(old_capture.released)
        while not worker.events.empty():
            event = worker.events.get_nowait()
            self.assertFalse(event["kind"] == "frame" and event["generation"] == 1)

    def test_failed_load_releases_capture_and_reports_error(self):
        capture = FakeCapture(opened=False)
        worker, _, _ = self.worker(capture=capture)
        worker.submit({"kind": "load", "generation": 1, "model_id": "test", "video": "bad.mp4"})
        error = self.event(worker, "error")
        self.assertIn("Cannot open video", error["message"])
        self.assertTrue(capture.released)

    def test_settings_reprocess_paused_current_frame(self):
        worker, model, capture = self.worker()
        self.load(worker)
        worker.submit({"kind": "settings", "conf": 0.7})
        frame = self.event(worker, "frame")
        self.assertEqual(frame["frame_index"], 0)
        self.assertEqual(capture.position, 1)
        self.assertEqual(model.calls[-1][1]["conf"], 0.7)

    def test_device_change_creates_a_fresh_model_backend(self):
        model, capture = FakeModel(), FakeCapture()
        loads = []
        def loader(model_id, weights_dir):
            loads.append((model_id, weights_dir))
            return model
        worker, _, _ = self.worker(model=model, capture=capture, loader=loader)
        self.load(worker)
        worker.submit({"kind": "settings", "device": "mps"})
        self.event(worker, "frame")
        self.assertEqual(len(loads), 2)
        self.assertEqual(model.calls[-1][1]["device"], "mps")
        self.assertEqual(capture.position, 1)

    def test_pause_waits_for_current_prediction_but_reads_no_next_frame(self):
        worker, model, capture = self.worker(capture=FakeCapture(length=100))
        self.load(worker)
        entered, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)
        model.entered, model.unblock = entered, unblock
        worker.submit({"kind": "play"})
        self.assertTrue(entered.wait(2))
        worker.submit({"kind": "pause"})
        unblock.set()
        while True:
            event = self.event(worker, "status")
            if event.get("playing") is False:
                break
        self.assertEqual(capture.position, 2)
        self.assertFalse(worker._playing)

    def test_close_does_not_wait_for_inference(self):
        entered, unblock = threading.Event(), threading.Event()
        worker, _, capture = self.worker(model=FakeModel(entered=entered, unblock=unblock))
        self.addCleanup(unblock.set)
        worker.submit({"kind": "load", "generation": 1, "model_id": "test", "video": "clip.mp4"})
        self.assertTrue(entered.wait(2))
        start = time.monotonic()
        worker.close()
        self.assertLess(time.monotonic() - start, 0.1)
        unblock.set()
        worker._thread.join(timeout=2)
        self.assertFalse(worker._thread.is_alive())
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
