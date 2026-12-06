import unittest
from unittest.mock import Mock, patch

import numpy as np

from participants.fast_student_policy import Driver
from simulation.grand_prix.policy import Observation


class QualifyingPresetTest(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.driver.weights = {}
        self.driver.inference = Mock()
        self.driver.inference.predict.return_value = (0.01, 0.65)
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def drive(self, phase, tick):
        return self.driver.drive(Observation(self.frame, 5.0, tick, phase))

    @patch("participants.fast_student_policy.RoadPreview")
    def test_standalone_phases_boost_speed_but_race_skips_preview(self, preview):
        preview.return_value.confidence = 1.0
        preview.return_value.curvature_ceiling.return_value = 8.0
        race = self.drive("race", 0)
        preview.assert_not_called()
        for phase in ("practice", "preflight", "official"):
            with self.subTest(phase=phase):
                solo = self.drive(phase, 0)
                self.assertGreater(solo.target_speed_mps, race.target_speed_mps)
                self.assertEqual(solo.steering_rad, race.steering_rad)
        self.assertEqual(self.drive("race", 1), race)
        self.assertEqual(preview.call_count, 3)

    @patch("participants.fast_student_policy.RoadPreview")
    def test_preview_limits_only_the_bonus_and_bonus_ramps_up(self, preview):
        road = preview.return_value
        road.confidence = 1.0
        road.curvature_ceiling.side_effect = [8.0, 4.0, 8.0]
        baseline = self.drive("race", 0)
        first = self.drive("official", 0)
        second = self.drive("official", 1)
        self.assertGreater(second.target_speed_mps, first.target_speed_mps)
        self.assertLessEqual(second.target_speed_mps, self.driver.speed_cap)
        self.assertEqual(self.drive("official", 9), baseline)
        self.assertEqual(self.drive("official", 20), first)
