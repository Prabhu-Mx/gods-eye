import unittest
from tracker import Tracker, iou

def det(x, label="person"):
    return {"bbox": [x,100,x+40,180], "class": label}

class TrackerTests(unittest.TestCase):
    def test_small_motion_keeps_id(self):
        tracker = Tracker("F")
        self.assertEqual(tracker.update([det(100)],0,640,480)[0]["track_id"],"F-1")
        self.assertEqual(tracker.update([det(105)],0.1,640,480)[0]["track_id"],"F-1")

    def test_one_to_one_and_class(self):
        tracker = Tracker("R")
        first = tracker.update([det(100),det(300)],0,640,480)
        self.assertEqual([d["track_id"] for d in first],["R-1","R-2"])
        second = tracker.update([det(305),det(102),det(100,"chair")],0.1,640,480)
        self.assertEqual([d["track_id"] for d in second],["R-2","R-1","R-3"])

    def test_expiry(self):
        tracker = Tracker("F")
        tracker.update([det(100)],0,640,480)
        tracker.update([],0.9,640,480)
        self.assertEqual(tracker.update([det(100)],1.0,640,480)[0]["track_id"],"F-2")

    def test_overlap(self):
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1)
        self.assertEqual(iou([0,0,10,10],[12,12,20,20]),0)

if __name__=="__main__":
    unittest.main()
