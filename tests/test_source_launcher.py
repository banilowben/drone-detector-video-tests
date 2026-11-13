"""Source launchers work without an editable install or a particular cwd."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("source_model_launcher", ROOT / "run_models.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class SourceLauncherTests(unittest.TestCase):
    def test_uninstalled_source_catalog_runs_from_another_folder(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-S", str(ROOT / "run_models.py"), "list"],
                                    cwd=directory, env=environment, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sapoepsilon-yolo11s", result.stdout)

    def test_fetch_and_verify_share_viewer_cache(self):
        for command in ("fetch", "verify"):
            with self.subTest(command=command), patch.object(launcher, "cli_main", return_value=0) as main:
                self.assertEqual(launcher.main([command, "sapoepsilon-yolo11s"]), 0)
                self.assertEqual(main.call_args.args[0], [command, "sapoepsilon-yolo11s", "--weights-dir", str(ROOT / "models/weights")])

    def test_custom_cache_is_preserved(self):
        for option in (["--weights-dir", "/custom/cache"], ["--weights-dir=/custom/cache"]):
            args = ["fetch", "sapoepsilon-yolo11s", *option]
            with patch.object(launcher, "cli_main", return_value=0) as main:
                launcher.main(args)
                main.assert_called_once_with(args)


if __name__ == "__main__":
    unittest.main()
