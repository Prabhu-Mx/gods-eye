import threading
import time
import unittest
import numpy as np
from depth import decode_depth, display_indices, DepthWorker, OUTPUT_SHAPE


class DepthTests(unittest.TestCase):
    def test_logit_conversion(self):
        x = np.zeros((1, *OUTPUT_SHAPE), np.float32)
        x[0, 0, 0, 0] = -5
        x[0, 0, 1, 0] = 5
        depth = decode_depth(x)
        self.assertEqual(depth.shape, OUTPUT_SHAPE[:2])
        self.assertAlmostEqual(float(depth[1, 1]), 1 / 5.009, places=6)
        self.assertGreater(depth[0, 0], depth[0, 1])

    def test_bad_output(self):
        with self.assertRaises(ValueError):
            decode_depth(np.zeros((3, 3)))
        x = np.zeros(OUTPUT_SHAPE, np.float32)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode_depth(x)

    def test_colour_scale(self):
        depth = np.arange(100, dtype=np.float32).reshape(10, 10)
        result = display_indices(depth)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[0, 0], 255)
        self.assertEqual(result[-1, -1], 0)
        self.assertTrue(np.all(display_indices(np.ones((2, 2))) == 128))

    def test_stale_and_failure(self):
        worker = DepthWorker({}, threading.Lock(), threading.Event())
        self.assertIsNone(worker.snapshot("front")[0])
        worker.state = "Running"
        worker.results["front"] = {"captured_at": time.monotonic(), "jpeg": b"test",
                                   "fps": 10, "inference_ms": 20, "seq": 2}
        self.assertEqual(worker.snapshot("front")[0], b"test")
        worker.results["front"]["captured_at"] -= 3
        self.assertIsNone(worker.snapshot("front")[0])
        worker.state = "Error"
        self.assertIsNone(worker.snapshot("front")[0])
