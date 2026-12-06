import unittest
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from participants.camera_motion import CameraMotion, YawDrive, YawExpansionDrive
from participants.worker_policy import Driver as Worker


class CameraMotionTest(unittest.TestCase):
    def setUp(self):
        pattern = np.random.default_rng(8).integers(0, 255, (240, 80, 3), dtype=np.uint8)
        self.frame = pattern.repeat(4, axis=1)

    def test_signed_motion_and_approach(self):
        for pixels in (-8, 8):
            motion = CameraMotion()
            self.assertEqual(motion.update(Observation(self.frame, 4, 0, "practice")), (0.0, 0.0))
            translated = np.roll(self.frame, pixels, axis=1)
            yaw, approach = motion.update(Observation(translated, 4, 1, "practice"))
            self.assertGreater(yaw * pixels, 0)
            self.assertAlmostEqual(approach, 0.0, delta=0.01)
        motion = CameraMotion()
        motion.update(Observation(self.frame, 4, 0, "practice"))
        expanded = np.concatenate((np.roll(self.frame, -8, axis=1)[:, :160],
                                   np.roll(self.frame, 8, axis=1)[:, 160:]), axis=1)
        yaw, approach = motion.update(Observation(expanded, 4, 1, "practice"))
        self.assertAlmostEqual(yaw, 0.0, delta=0.01)
        self.assertAlmostEqual(approach, 2 / 17, delta=0.01)

    def test_gap_phase_restart_and_flat_images_do_not_generate_motion(self):
        translated = np.roll(self.frame, 8, axis=1)
        for tick, phase in ((0, "practice"), (2, "practice"), (1, "race")):
            motion = CameraMotion()
            motion.update(Observation(self.frame, 4, 0, "practice"))
            self.assertEqual(motion.update(Observation(translated, 4, tick, phase)), (0.0, 0.0))
        motion = CameraMotion()
        flat = np.full_like(self.frame, 80)
        motion.update(Observation(flat, 4, 0, "practice"))
        self.assertEqual(motion.update(Observation(flat, 4, 1, "practice")), (0.0, 0.0))

    def test_only_expansion_variant_reduces_speed_and_no_motion_preserves_action(self):
        baseline = Action(0.20, 5.5)
        observation = Observation(self.frame, 5, 0, "practice")
        for variant, expected_speed in ((YawDrive, 5.5), (YawExpansionDrive, 5.1)):
            driver = variant()
            driver.motion = CameraMotion()
            with patch.object(Worker, "_drive", return_value=baseline):
                self.assertIs(driver.drive(observation), baseline)
                with patch.object(driver.motion, "update", return_value=(0.10, 0.20)):
                    action = driver.drive(observation)
            self.assertAlmostEqual(action.steering_rad, 0.183)
            self.assertAlmostEqual(action.target_speed_mps, expected_speed)


if __name__ == "__main__":
    unittest.main()
