import unittest
import numpy as np
from avm import AVMRenderer, camera_status, ground_to_canvas, merge_layers, pixel_to_canvas

try:
    import cv2
except ImportError:
    cv2 = None


class AVMTests(unittest.TestCase):
    def test_axes(self):
        m = ground_to_canvas(4, 9)
        np.testing.assert_allclose(m @ [0, 0, 1], [4, 4, 1])
        np.testing.assert_allclose(m @ [4, 4, 1], [8, 0, 1])
        np.testing.assert_allclose(m @ [-4, -4, 1], [0, 8, 1])

    def test_composed_projection(self):
        model = {"matrix": [[.1, 0, -1], [0, -.1, 2], [0, 0, 1]]}
        np.testing.assert_allclose(pixel_to_canvas(model, 4, 9) @ [10, 10, 1], [4, 3, 1])

    def test_camera_gates(self):
        frame = np.zeros((10, 20, 3), np.uint8)
        item = (1, 10, frame)
        model = {"width": 20, "height": 10, "checks_passed": False}
        self.assertEqual(camera_status(item, model, 10), "unchecked")
        self.assertEqual(camera_status(item, model, 10, True), "unchecked preview")
        self.assertEqual(camera_status(item, model, 13, True), "stale")
        self.assertEqual(camera_status(item, None, 10), "not calibrated")
        model["checks_passed"] = True
        self.assertEqual(camera_status(item, model, 10), "checked")
        model["width"] = 21
        self.assertEqual(camera_status(item, model, 10), "resolution changed")

    def test_mask_and_overlap(self):
        bg = np.zeros((2, 3, 3), np.uint8) + 7
        front = np.zeros_like(bg) + 20
        rear = np.zeros_like(bg) + 40
        a = np.array([[1, 1, 0], [0, 0, 0]])
        b = np.array([[0, 1, 1], [0, 0, 0]])
        out, covered, overlap = merge_layers(bg, [(front, a), (rear, b)])
        np.testing.assert_array_equal(out[:, :, 0], [[20, 20, 40], [7, 7, 7]])
        self.assertEqual(covered.sum(), 3)
        self.assertEqual(overlap.sum(), 1)
        np.testing.assert_array_equal(bg, 7 + np.zeros_like(bg))

    @unittest.skipIf(cv2 is None, "OpenCV unavailable")
    def test_render_and_validation(self):
        renderer = AVMRenderer(4, 128)
        model = {"matrix": [[.1, 0, -2], [0, -.1, 4], [0, 0, 1]],
                 "width": 40, "height": 40, "checks_passed": True,
                 "hull": [[10, 10], [30, 10], [30, 30], [10, 30]]}
        frame = np.zeros((40, 40, 3), np.uint8) + 200
        args = ({"front": (1, 10, frame)}, {"front": model}, 10)
        jpeg, status = renderer.render(*args)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (128, 128, 3))
        self.assertGreater(status["coverage_pct"], 0)
        self.assertLess(status["coverage_pct"], 15)
        self.assertGreater(image[32, 64].mean(), 150)
        self.assertLess(image[120, 6].mean(), 80)
        model["checks_passed"] = False
        _, status = renderer.render(*args)
        self.assertEqual(status["coverage_pct"], 0)
        _, status = renderer.render(*args, preview=True)
        self.assertGreater(status["coverage_pct"], 0)


if __name__ == "__main__":
    unittest.main()
