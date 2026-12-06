import unittest
from unittest.mock import Mock, patch

import numpy as np

from participants.fast_student_policy import Driver, _QualifyingPreset
from participants.worker_policy import Driver as Worker
from simulation.grand_prix.policy import Action, Observation


class QualifyingPresetTest(unittest.TestCase):
    def setUp(self):
        self.driver = Driver()
        self.driver.weights = {}
        self.driver.inference = Mock()
        self.driver.inference.predict.return_value = (0.01, 0.65)
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def drive(self, phase, tick):
        return self.driver.drive(Observation(self.frame, 5.0, tick, phase))

    def test_standalone_phases_boost_speed_and_steering_but_race_does_not(self):
        race = self.drive("race", 0)
        for phase in ("practice", "preflight", "official"):
            with self.subTest(phase=phase):
                solo = self.drive(phase, 0)
                self.assertGreater(solo.target_speed_mps, race.target_speed_mps)
                self.assertGreater(solo.steering_rad, race.steering_rad)
        self.assertEqual(self.drive("race", 1), race)

    def test_bonus_ramps_up_and_resets_at_tick_gap(self):
        first = self.drive("official", 0)
        second = self.drive("official", 1)
        self.assertGreater(second.target_speed_mps, first.target_speed_mps)
        self.assertLessEqual(second.target_speed_mps, self.driver.speed_cap)
        self.assertEqual(self.drive("official", 20), first)

    def test_braking_and_tight_turns_keep_neural_speed(self):
        preset = _QualifyingPreset()
        action = Action(0.02, 7.0)
        braking = preset.apply(Observation(self.frame, 7.4, 0, "official"), action, 8.0)
        self.assertEqual(braking.target_speed_mps, action.target_speed_mps)
        corner = preset.apply(Observation(self.frame, 6.8, 1, "official"), Action(0.24, 7.0), 8.0)
        self.assertEqual(corner.target_speed_mps, action.target_speed_mps)

    def test_worker_warms_practice_and_clears_state(self):
        expected = self.drive("practice", 0)
        worker = Worker()
        worker.policy = self.driver
        with patch.object(self.driver, "drive", wraps=self.driver.drive) as drive:
            worker._warmup_vision()
        self.assertEqual(
            [(call.args[0].phase, call.args[0].tick) for call in drive.call_args_list],
            [("race", 0), ("race", 1), ("race", 2), ("practice", 0)],
        )
        self.assertIsNone(self.driver.controller.previous_key)
        self.assertIsNone(self.driver._qualifying_preset.previous_key)
        self.assertEqual(self.driver._qualifying_preset.previous_boost, 0.0)
        self.assertEqual(self.driver._qualifying_preset.previous_steering, 0.0)
        self.assertEqual(worker.drive(Observation(self.frame, 5.0, 0, "practice")), expected)
