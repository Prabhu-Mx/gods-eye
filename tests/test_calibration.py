import tempfile
import unittest
from pathlib import Path
import numpy as np
from calibration import fit, estimate_point, CalibrationStore

def reference(u, v):
    d = 1.0 + v / 1000.0
    return ((u - 320) / 140.0 / d, (480 - v) / 120.0 / d)

def marker(u, v, kind="fit"):
    x, y = reference(u, v)
    return {"u": u, "v": v, "x": x, "y": y, "kind": kind}

def example():
    return [marker(u,v) for v in (140, 270, 420) for u in (150, 510)] + [
        marker(250,200,"check"), marker(430,350,"check")]

class CalibrationTests(unittest.TestCase):
    def test_projective_fit_and_validation(self):
        model = fit(example(), 640, 480)
        self.assertTrue(model["checks_passed"])
        self.assertLess(model["fit_rmse_m"], 0.001)
        self.assertLess(model["check_rmse_m"], 0.001)
        p = estimate_point(model, [310,300], 640,480)
        x,y = reference(310,300)
        self.assertAlmostEqual(p["x_m"], x, places=3)
        self.assertAlmostEqual(p["y_m"], y, places=3)
        self.assertIsNone(estimate_point(model, [10, 10], 640,480))
        self.assertIsNone(estimate_point(model, [310,300], 800,600))

    def test_no_checks_and_wrong_checks(self):
        model = fit(example()[:6],640,480)
        self.assertFalse(model["checks_passed"])
        points = example()
        points[-1]["x"] += 1
        self.assertFalse(fit(points,640,480)["checks_passed"])

    def test_degenerate_and_duplicate(self):
        points = [marker(100+i*20, 200) for i in range(6)]
        with self.assertRaises(ValueError):
            fit(points,640,480)
        points = example()
        points[1] = dict(points[0])
        with self.assertRaises(ValueError):
            fit(points,640,480)

    def test_store_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"calibration.local.json"
            store = CalibrationStore(path)
            store.save("front", "/dev/video0", example(),640,480)
            self.assertTrue(CalibrationStore(path).get("front","/dev/video0")["checks_passed"])
            self.assertIsNone(store.get("front","/dev/video2"))
            store.clear("front")
            self.assertIsNone(CalibrationStore(path).get("front","/dev/video0"))

if __name__ == "__main__":
    unittest.main()
