import unittest
from unittest.mock import patch

import numpy as np

from participants.rookie_policy import Driver
from simulation.grand_prix.policy import Observation


class RookiePolicyTest(unittest.TestCase):
    def test_speed_bonus_yields_to_turning_or_learned_braking(self):
        observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "practice")
        driver = Driver()
        for steering, speed, bonus in ((0.0, 5.0, 1.5), (0.075, 5.0, 0.75),
                                        (0.25, 5.0, 0.0), (-0.25, 5.0, 0.0),
                                        (0.0, 3.0, 0.0)):
            with (self.subTest(steering=steering, speed=speed),
                  patch("participants.rookie_policy.camera_features", return_value=(None, None)),
                  patch.object(driver, "policy", create=True) as policy):
                policy.predict.return_value = steering, speed
                action = driver.drive(observation)
                self.assertEqual(action.steering_rad, steering)
                self.assertAlmostEqual(action.target_speed_mps, speed + bonus)

    def test_stops_when_road_is_not_visible(self):
        observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "practice")
        with patch("participants.rookie_policy.camera_features", return_value=None):
            self.assertEqual(Driver().drive(observation).target_speed_mps, 0.0)


if __name__ == "__main__":
    unittest.main()
