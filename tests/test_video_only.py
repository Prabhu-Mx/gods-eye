import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class VideoOnlyTests(unittest.TestCase):
    def test_app_has_no_detection_imports(self):
        tree = ast.parse((ROOT / "app.py").read_text())
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        self.assertFalse(modules & {"hailo_platform", "tracker"})
        self.assertNotIn("pipeline.infer", (ROOT / "app.py").read_text())

    def test_video_navigation(self):
        page = (ROOT / "avm.html").read_text()
        self.assertIn('href="/cameras"', page)
        self.assertIn('href="/calibration"', page)
        self.assertNotIn('href="/world"', page)
        self.assertIn("/api/avm/frame", page)
        self.assertIn("/snapshot/", (ROOT / "cameras.html").read_text())
