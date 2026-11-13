import hashlib
import io
import json
from pathlib import Path
import shlex
import ssl
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from urllib.error import URLError

from drone_models import ModelError, get_model_spec, load_catalog, load_model
from drone_models.__main__ import main
from drone_models.weights import download_context, fetch_command, fetch_weights, verify_weights


class ModelCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.payload = b"a tiny checkpoint fixture"
        self.spec = dict(get_model_spec("sapoepsilon-yolo11s"))
        self.spec.update(size_bytes=len(self.payload), sha256=hashlib.sha256(self.payload).hexdigest())

    def write_fixture(self, data=None):
        path = self.directory / self.spec["asset_name"]
        path.write_bytes(self.payload if data is None else data)
        return path

    def test_catalog_has_six_unique_pinned_detectors(self):
        catalog = load_catalog()
        self.assertEqual(len(catalog), 6)
        self.assertEqual(catalog["tomsmail-yolov8n"]["drone_class_names"], ["quadcopter", "fixed-wing"])

    def test_catalog_rejects_duplicate_id(self):
        path = self.directory / "registry.json"
        path.write_text(json.dumps({"schema_version": 1, "models": [self.spec, self.spec]}))
        with self.assertRaisesRegex(ModelError, "Duplicate"):
            load_catalog(path)

    def test_catalog_rejects_unpinned_url_and_path_escape(self):
        for change in ({"download_url": "https://huggingface.co/repo/resolve/main/best.pt"}, {"asset_name": "../escape.pt"}):
            with self.subTest(change=change):
                path = self.directory / "registry.json"
                path.write_text(json.dumps({"schema_version": 1, "models": [dict(self.spec, **change)]}))
                with self.assertRaises(ModelError):
                    load_catalog(path)

    def test_unknown_model_does_not_download(self):
        with patch("drone_models.weights.urlopen") as request:
            with self.assertRaisesRegex(ModelError, "Unknown model"):
                load_model("yolo11n.pt", self.directory)
            request.assert_not_called()

    def test_valid_cache_is_reused_without_network(self):
        path = self.write_fixture()
        with patch("drone_models.weights.urlopen") as request:
            self.assertEqual(fetch_weights(self.spec, self.directory), path)
            request.assert_not_called()

    def test_same_size_corrupt_cache_is_rejected(self):
        self.write_fixture(b"x" * len(self.payload))
        with self.assertRaisesRegex(ModelError, "SHA-256 mismatch"):
            verify_weights(self.spec, self.directory)

    def test_good_download_is_verified_before_install(self):
        with patch("drone_models.weights.urlopen", return_value=io.BytesIO(self.payload)):
            path = fetch_weights(self.spec, self.directory)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertFalse(list(self.directory.glob("*.part")))

    def test_bad_downloads_leave_no_checkpoint(self):
        for payload in (b"short", b"x" * len(self.payload), self.payload + b"extra"):
            with self.subTest(payload=payload):
                with patch("drone_models.weights.urlopen", return_value=io.BytesIO(payload)):
                    with self.assertRaises(ModelError):
                        fetch_weights(self.spec, self.directory)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_failed_forced_download_preserves_existing_file(self):
        path = self.write_fixture()
        with patch("drone_models.weights.urlopen", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                fetch_weights(self.spec, self.directory, force=True)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertFalse(list(self.directory.glob("*.part")))

    def test_missing_checkpoint_produces_fetch_instruction(self):
        with self.assertRaisesRegex(ModelError, "Click Download model") as raised:
            verify_weights(self.spec, self.directory)
        self.assertIn(fetch_command(self.spec, self.directory), str(raised.exception))

    def test_recovery_command_uses_current_python_and_actual_cache(self):
        command = shlex.split(fetch_command(self.spec, self.directory / "space dir", force=True))
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(command[1]), Path(__file__).resolve().parents[1] / "run_models.py")
        self.assertEqual(command[2:4], ["fetch", self.spec["id"]])
        self.assertEqual(command[command.index("--weights-dir") + 1], str((self.directory / "space dir").resolve()))
        self.assertEqual(command[-1], "--force")

    def test_download_adds_ca_roots_without_disabling_verification(self):
        fake_context = types.SimpleNamespace(load_verify_locations=unittest.mock.Mock())
        fake_certifi = types.SimpleNamespace(where=lambda: "/trusted/roots.pem")
        with patch("drone_models.weights.ssl.create_default_context", return_value=fake_context), patch.dict(sys.modules, certifi=fake_certifi):
            self.assertIs(download_context(), fake_context)
        fake_context.load_verify_locations.assert_called_once_with(cafile="/trusted/roots.pem")
        real_context = download_context()
        self.assertEqual(real_context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(real_context.check_hostname)

    def test_network_failure_retains_reason_and_cleans_temporary_file(self):
        with patch("drone_models.weights.urlopen", side_effect=URLError("offline test")):
            with self.assertRaisesRegex(ModelError, "offline test"):
                fetch_weights(self.spec, self.directory)
        self.assertFalse(list(self.directory.iterdir()))

    def test_certificate_failure_offers_verified_ca_recovery(self):
        error = URLError(ssl.SSLCertVerificationError("certificate verify failed"))
        with patch("drone_models.weights.urlopen", side_effect=error):
            with self.assertRaisesRegex(ModelError, "pip install --upgrade certifi"):
                fetch_weights(self.spec, self.directory)

    def load_fake(self, names, task="detect"):
        fake = types.SimpleNamespace(names=names, task=task)
        module = types.SimpleNamespace(YOLO=lambda path: fake)
        with patch("drone_models.get_model_spec", return_value=self.spec), patch("drone_models.verify_weights", return_value=self.directory / "fake.pt"), patch.dict(sys.modules, ultralytics=module):
            return load_model(self.spec["id"], self.directory)

    def test_loader_rejects_generic_classes_and_wrong_task(self):
        for names, task in (({0: "person", 1: "bird"}, "detect"), ({0: "drone"}, "classify")):
            with self.subTest(names=names, task=task), self.assertRaises(ModelError):
                self.load_fake(names, task)

    def test_loader_preserves_drone_class_mapping(self):
        self.spec["drone_class_names"] = ["quadcopter", "fixed-wing"]
        model = self.load_fake({0: "quadcopter", 1: "fixed-wing"})
        self.assertEqual(model.drone_class_ids, [0, 1])
        self.assertEqual(model.drone_model_id, self.spec["id"])

    def test_cli_list_is_inference_dependency_free(self):
        with patch.dict(sys.modules, ultralytics=None), patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(main(["list"]), 0)
        self.assertIn("sapoepsilon-yolo11s", output.getvalue())


if __name__ == "__main__":
    unittest.main()
