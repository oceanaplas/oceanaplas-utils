"""Run: python -m unittest test_utils -v"""
import unittest
from datetime import datetime, timedelta

import litter_survey
import tag_track

try:
    import cv2
    import numpy as np
    import debris_detect
    import creature_track
except ImportError:
    cv2 = None


def fixes(points, start=datetime(2026, 1, 1), step_hours=1):
    return [(start + i * timedelta(hours=step_hours), la, lo) for i, (la, lo) in enumerate(points)]


class TestHaversine(unittest.TestCase):
    def test_known_distance(self):
        # equator: 1 degree of longitude ~ 111.195 km
        d = tag_track.haversine_km(0, 0, 0, 1)
        self.assertAlmostEqual(d, 111.195, places=2)

    def test_zero(self):
        self.assertEqual(tag_track.haversine_km(1, 2, 1, 2), 0)


class TestSpeedFilter(unittest.TestCase):
    def test_drops_teleported_fix(self):
        track = fixes([(0, 0), (0, 0.01), (10, 10), (0, 0.02)])
        kept = tag_track.speed_filter(track, max_speed=10)
        self.assertEqual(len(kept), 3)
        self.assertNotIn((10, 10), [(f[1], f[2]) for f in kept])

    def test_drops_unsorted_time_backwards(self):
        t = datetime(2026, 1, 1)
        track = [(t, 0, 0), (t + timedelta(hours=1), 0, 0.01), (t, 0, 0.02)]
        self.assertEqual(len(tag_track.speed_filter(track)), 2)


class TestMcpArea(unittest.TestCase):
    def test_unit_square_in_xy(self):
        # 1x1 km square around centre -> area ~1 km2
        k = tag_track.EARTH_KM
        import math
        d = math.degrees(0.5 / k)  # 0.5 km in degrees at lat 0
        pts = fixes([(-d, -d), (-d, d), (d, -d), (d, d)])
        self.assertAlmostEqual(tag_track.mcp_area_km2(tag_track.to_xy(pts)), 1.0, places=2)

    def test_too_few_points(self):
        self.assertEqual(tag_track.mcp_area_km2([(0, 0), (1, 1)]), 0.0)


class TestSummariseTrack(unittest.TestCase):
    def test_stats(self):
        s = tag_track.summarise(fixes([(0, 0), (0, 0.01), (0, 0.02)]), max_speed=10)
        self.assertEqual(s["kept"], 3)
        self.assertEqual(s["dropped"], 0)
        self.assertAlmostEqual(s["distance_km"], 2.224, places=2)
        self.assertAlmostEqual(s["days"], 2 / 24, places=2)

    def test_raises_on_too_few_kept(self):
        track = fixes([(0, 0), (50, 50)])
        with self.assertRaises(ValueError):
            tag_track.summarise(track, max_speed=1)


class TestLitterSurvey(unittest.TestCase):
    def test_summarise(self):
        items = litter_survey.Counter({"bottles": 40, "rope": 10})
        materials = litter_survey.Counter({"plastic": 40, "synthetic": 10})
        s = litter_survey.summarise(items, materials, length_m=200)
        self.assertEqual(s["total_items"], 50)
        self.assertEqual(s["items_per_100m"], 25.0)
        name, n, per100, pct = s["categories"][0]
        self.assertEqual((name, n, per100, pct), ("bottles", 40, 20.0, 80.0))

    def test_raises_on_empty(self):
        with self.assertRaises(ValueError):
            litter_survey.summarise(litter_survey.Counter(), litter_survey.Counter())


@unittest.skipUnless(cv2, "opencv-python not installed")
class TestDebrisDetect(unittest.TestCase):
    def _img_with_blob(self):
        img = np.full((600, 800, 3), (150, 180, 200), np.uint8)
        cv2.rectangle(img, (300, 250), (340, 300), (30, 40, 20), -1)
        return img

    def test_detects_dark_blob_on_uniform_bg(self):
        blobs = debris_detect.detect(self._img_with_blob(), min_area=200)
        self.assertEqual(len(blobs), 1)
        x, y, w, h, area, mean = blobs[0]
        self.assertTrue(x <= 300 and y <= 250 and x + w >= 340 and y + h >= 300)
        self.assertEqual(mean, (30, 40, 20))

    def test_min_area_filters_small_blobs(self):
        blobs = debris_detect.detect(self._img_with_blob(), min_area=10000)
        self.assertEqual(blobs, [])


@unittest.skipUnless(cv2, "opencv-python not installed")
class TestTracker(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(creature_track.iou([0, 0, 10, 10], [5, 0, 10, 10]), 1 / 3)
        self.assertEqual(creature_track.iou([0, 0, 10, 10], [20, 0, 10, 10]), 0.0)

    def test_tracks_same_object_across_frames(self):
        creature_track.Track._next_id = 1
        tracks = []
        box = [0, 0, 20, 20]
        for f in range(5):
            box = [box[0] + 5, box[1], 20, 20]
            creature_track.update_tracks(tracks, [(box, 0.9, 4)], f)
        self.assertEqual(len(tracks), 1)
        s = tracks[0].summary(["a", "b", "c", "d", "fish"], fps=10)
        self.assertEqual(s["class"], "fish")
        self.assertEqual(s["frames"], 5)
        self.assertAlmostEqual(s["net_displacement_px"], 20.0)

    def test_new_track_for_new_object(self):
        creature_track.Track._next_id = 1
        tracks = []
        creature_track.update_tracks(tracks, [([0, 0, 20, 20], 0.9, 0)], 0)
        creature_track.update_tracks(tracks, [([500, 300, 20, 20], 0.9, 0)], 1)
        self.assertEqual(len(tracks), 2)


if __name__ == "__main__":
    unittest.main()
