import unittest
from unittest.mock import patch

import numpy as np

from participants.cv_planner import _centerline, _DISTANCES, _LATERAL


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
