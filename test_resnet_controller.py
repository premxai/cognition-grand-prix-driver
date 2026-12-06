from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from participants.vision_resnet_policy import CHECKPOINT, TUNED_CONTROLLER, Controller, ControllerConfig, Driver, _Inference
from participants.worker_policy import Driver as Worker
from simulation.grand_prix.policy import CarState, Observation
from tune_resnet import feasible, lap_cost, RACE_LAPS


class ResNetControllerTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((120, 160, 3), np.uint8)

    def observation(self, speed, tick=0, strikes=0):
        return Observation(self.frame, speed, tick, "race", car_state=CarState(track_limit_strikes=strikes))

    def test_gain_and_smoothing_are_speed_scheduled(self):
        config = ControllerConfig(low_speed_gain=0.9, high_speed_gain=1.1, steering_smoothing=0.4)
        controller = Controller(config)
        self.assertAlmostEqual(controller.action(self.observation(0), 0.2, 5, 8).steering_rad, 0.18)
        self.assertAlmostEqual(controller.action(self.observation(8, 1), 0.2, 5, 8).steering_rad, 0.204)
        self.assertAlmostEqual(controller.action(self.observation(8, 3), 0.2, 5, 8).steering_rad, 0.22)

    def test_strikes_derate_and_speed_falls_faster_than_it_rises(self):
        config = ControllerConfig(rise_smoothing=0.5, strike_derate=0.1)
        controller = Controller(config)
        self.assertEqual(controller.action(self.observation(4), 0, 4, 8).target_speed_mps, 4)
        self.assertEqual(controller.action(self.observation(4, 1), 0, 8, 8).target_speed_mps, 6)
        self.assertEqual(controller.action(self.observation(6, 2, strikes=2), 0, 5, 8).target_speed_mps, 4)

    def test_camera_preview_reduces_the_target_before_a_bend(self):
        cfg = ControllerConfig(preview_weight=0.5)
        controller = Controller(cfg)
        straight_x = np.arange(1, 10.25, 0.25)
        bend_y = np.maximum(straight_x - 2, 0)
        with patch("participants.vision_resnet_policy._centerline",
                   side_effect=[(straight_x, np.zeros_like(straight_x)), (straight_x, bend_y)]):
            straight = controller.action(self.observation(6), 0, 7, 8)
            bend = controller.action(self.observation(6, 1), 0, 7, 8)
        self.assertGreater(straight.target_speed_mps, 7)
        self.assertLess(bend.target_speed_mps, 7)

    def test_official_worker_passes_config_only_to_resnet(self):
        config = ControllerConfig(speed_scale=1.1)
        with (patch.object(Path, "is_file", lambda path: path.name == CHECKPOINT),
              patch.object(Driver, "load"), patch.object(Worker, "_warmup_vision")):
            for worker, expected in ((Worker(), TUNED_CONTROLLER), (Worker(config), config)):
                worker.load(Path("weights"))
                self.assertIs(worker.policy.controller_config, expected)

    def test_straight_boost_requires_road_steering_and_learned_speed_to_agree(self):
        controller = Controller(ControllerConfig(straight_speed_boost=0.9))
        with patch("participants.vision_resnet_policy._preview_speed",
                   side_effect=[8.0, 6.7, 8.0, 8.0, None, 8.0]):
            action = lambda steer=0.0, speed=6.8: controller.action(self.observation(6), steer, speed, 8)
            self.assertAlmostEqual(action().target_speed_mps, 7.7)
            self.assertEqual(action().target_speed_mps, 6.8)
            self.assertEqual(action(steer=0.12).target_speed_mps, 6.8)
            self.assertEqual(action(speed=5.5).target_speed_mps, 5.5)
            self.assertEqual(action().target_speed_mps, 6.8)
            self.assertEqual(action(speed=7.9).target_speed_mps, 8.0)

    def test_max_pool_matches_padded_3x3_stride_2_reference(self):
        inference = _Inference()
        rng = np.random.default_rng(42)
        for _ in range(2):
            stem = rng.uniform(-10, -1, size=inference.stem.out.shape).astype(np.float32)
            padded = np.pad(stem, ((1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
            expected = windows[::2, ::2].max(axis=(-2, -1))
            np.testing.assert_array_equal(inference._max_pool(stem), expected)

    def test_worker_warms_the_race_path_and_resets_driving_state(self):
        def load(driver, _weights):
            driver.speed_cap = 8.0
            driver.controller = Controller(driver.controller_config)
            driver.inference = Mock()
            driver.inference.predict.return_value = (0.0, 0.5)
            driver.weights = {}

        worker = Worker()
        race_actions = []
        drive = worker.drive

        def record(observation):
            action = drive(observation)
            race_actions.append((observation.tick, action, worker._opponent_guard.side))
            return action

        with (patch.object(Path, "is_file", lambda path: path.name == CHECKPOINT),
              patch.object(Driver, "load", load), patch.object(worker, "drive", side_effect=record)):
            worker.load(Path("weights"))

        self.assertEqual([tick for tick, _, _ in race_actions], [0, 1, 2])
        self.assertTrue(all(action.pit_request and side for _, action, side in race_actions))
        self.assertEqual(worker.policy.inference.predict.call_count, 3)
        self.assertIsNone(worker.policy.controller.previous)
        self.assertIsNone(worker.policy.controller.previous_key)
        self.assertEqual(worker._opponent_guard.side, 0)
        self.assertFalse(worker._recent_track_speeds)

    def test_default_controller_is_passthrough(self):
        controller = Controller(ControllerConfig())
        self.assertEqual(controller.action(self.observation(2, strikes=4), -0.2, 2, 8).target_speed_mps, 2)
        action = controller.action(self.observation(8, 1, strikes=4), 0.3, 8, 8)
        self.assertEqual((action.steering_rad, action.target_speed_mps), (0.3, 8))

    def test_hard_gate_rejects_three_strikes_and_incomplete_races(self):
        result = {"track_length_m": 1000.0, "lap_time_s": 80.0, "progress_m": 1000.0,
                  "laps": RACE_LAPS, "reason": "completed", "track_limit_excursions": 2}
        self.assertTrue(feasible(result, RACE_LAPS))
        self.assertFalse(feasible(dict(result, track_limit_excursions=3), RACE_LAPS))
        self.assertFalse(feasible(dict(result, laps=9), RACE_LAPS))
        self.assertEqual(lap_cost(result), 200.0)


if __name__ == "__main__":
    unittest.main()
