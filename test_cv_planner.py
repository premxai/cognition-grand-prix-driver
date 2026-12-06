import unittest
from unittest.mock import patch

import numpy as np

from participants.cv_planner import RoadPreview, _centerline, _DISTANCES, _LATERAL


class CenterlineTest(unittest.TestCase):
    def test_short_gaps_join_only_within_a_strip(self):
        rows = np.arange(4)
        cols = np.tile(np.arange(len(_LATERAL)), (len(rows), 1))
        frame = np.zeros((len(rows), len(_LATERAL), 3), dtype=np.uint8)
        frame[0, 240:278] = frame[0, 283:321] = 80
        frame[1, 240:278] = frame[1, 284:321] = 80
        frame[2, 275:286] = 80
        frame[3, 240:321] = 80
        with patch("participants.cv_planner._ground_pixels", return_value=(rows, cols, cols >= 0)):
            forward, lateral = _centerline(frame)
        np.testing.assert_array_equal(forward, _DISTANCES[:2])
        np.testing.assert_array_equal(lateral, [
            (_LATERAL[240] + _LATERAL[320]) / 2,
            (_LATERAL[240] + _LATERAL[277]) / 2,
        ])

    def test_no_visible_road(self):
        forward, lateral = _centerline(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual((len(forward), len(lateral)), (0, 0))

    def test_preview_camera_intrinsics_by_resolution(self):
        with patch("participants.cv_planner._ground_pixels") as ground_pixels:
            for shape, calibration in (((240, 320), (102.7, 7.88, 0.216)), ((120, 160), ())):
                RoadPreview(np.zeros((*shape, 3), dtype=np.uint8)).ground_pixels
                ground_pixels.assert_called_with(*shape, *calibration)

    def test_adaptive_preview_uses_nearby_tinted_tarmac(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, 90:230] = [105, 75, 110]
        self.assertEqual(len(_centerline(frame)[0]), 0)
        forward, lateral = RoadPreview(frame).centerline
        self.assertGreater(len(forward), 20)
        self.assertLess(np.max(np.abs(lateral)), 0.1)
        frame[180:210, 150:170] = [100, 200, 50]
        self.assertIsNone(RoadPreview(frame).profile)

    def test_neutral_patch_keeps_normal_road_thresholds(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, 45:115] = [91, 80, 95]
        frame[:, 45:65] = [70, 80, 73]
        preview = RoadPreview(frame)
        self.assertIsNone(preview.profile)
        for normal, shared in zip(_centerline(frame), preview.centerline):
            np.testing.assert_array_equal(normal, shared)

    def test_curvature_ceiling_is_confidence_gated(self):
        preview = RoadPreview(np.empty((240, 320, 3), dtype=np.uint8))
        x = _DISTANCES
        y = np.maximum(0, x - 4)
        params = dict(a_lat=3.0, decel=3.0, conf_thresh=0.8, pd_gain=0.0, speed_cap=8.0)
        preview.centerline = (x, y)
        self.assertLess(preview.curvature_ceiling(8.0, **params), 8.0)
        preview.centerline = (x[:17], y[:17])
        self.assertEqual(preview.curvature_ceiling(8.0, **params), 8.0)

    def test_tinted_near_road_does_not_hide_neutral_road_ahead(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[114:, 90:230] = [105, 75, 110]
        frame[:114, 90:230] = 80
        preview = RoadPreview(frame)
        self.assertIsNotNone(preview.profile)
        rows, _, _ = preview.ground_pixels
        self.assertGreaterEqual(rows[0], 114)
        self.assertLess(rows[-1], 114)
        forward, _ = preview.centerline
        np.testing.assert_array_equal(forward, _DISTANCES)

    def test_curvature_ceiling_propagates_a_bend_limit_backward(self):
        preview = RoadPreview(np.empty((240, 320, 3), dtype=np.uint8))
        x = _DISTANCES
        preview.centerline = (x, np.maximum(0, x - 4))
        params = dict(a_lat=3.0, conf_thresh=0.8, speed_cap=8.0)
        early = preview.curvature_ceiling(8.0, decel=2.0, pd_gain=0.0, **params)
        late = preview.curvature_ceiling(8.0, decel=5.0, pd_gain=0.0, **params)
        self.assertLess(early, late)
        self.assertLess(late, 8.0)
        self.assertLess(preview.curvature_ceiling(8.0, decel=2.0, pd_gain=0.1, **params), early)
