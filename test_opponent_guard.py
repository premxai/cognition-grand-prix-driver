import math
import unittest
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation, OpponentReading

from driver import Drive


class OpponentGuardTest(unittest.TestCase):
    def setUp(self):
        self.driver = Drive()
        self.frame = np.zeros((1, 1, 3), dtype=np.uint8)
        self.base_action = Action(0.2, 5.0, pit_request=True, pit_compound="hard")

    def drive(self, *opponents, phase="race", action=None, speed=4.0):
        observation = Observation(self.frame, speed, 0, phase, opponents=opponents)
        with patch.object(self.driver, "_drive", return_value=action or self.base_action):
            return self.driver.drive(observation)

    def test_close_leader_caps_speed_without_losing_pit_intent(self):
        car = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6,
                              track_closing_speed_mps=2.0, length_m=0.58, width_m=0.31)
        action = self.drive(car)
        self.assertEqual(action.target_speed_mps, 2.0)
        self.assertEqual(action.steering_rad, self.base_action.steering_rad)
        self.assertTrue(action.pit_request)
        self.assertEqual(action.pit_compound, "hard")

    def test_side_overlap_blocks_steering_toward_but_not_away(self):
        car = OpponentReading(valid=True, range_m=0.5, longitudinal_m=0.2, lateral_m=0.46,
                              track_gap_m=0.2, width_m=0.31, length_m=0.58)
        self.assertEqual(self.drive(car).steering_rad, 0)
        away = Action(-0.2, 5.0, pit_request=True)
        self.assertEqual(self.drive(car, action=away).steering_rad, away.steering_rad)

    def test_leader_outside_braking_range_does_not_cap_speed(self):
        car = OpponentReading(valid=True, range_m=3, longitudinal_m=3, track_gap_m=3,
                              track_closing_speed_mps=2, length_m=0.58, width_m=0.31)
        self.assertIs(self.drive(car), self.base_action)

    def test_stopped_leader_can_be_passed_from_a_standstill(self):
        self.frame = np.full((120, 160, 3), 75, dtype=np.uint8)
        stopped = OpponentReading(valid=True, range_m=0.85, longitudinal_m=0.85, track_gap_m=0.85,
                                  length_m=0.58, width_m=0.31)
        action = self.drive(stopped, speed=0.0)
        self.assertGreater(action.steering_rad, 0)
        self.assertGreater(action.target_speed_mps, 0)
        self.assertLessEqual(action.target_speed_mps, 0.6)

    def test_brakes_for_a_stopped_car_rotated_across_the_lane(self):
        crossing = OpponentReading(valid=True, range_m=0.81, longitudinal_m=0.8, lateral_m=-0.1,
                                   track_gap_m=0.8, track_closing_speed_mps=4.0,
                                   relative_heading_rad=math.pi / 2, length_m=0.58, width_m=0.31)
        self.assertEqual(self.drive(crossing).target_speed_mps, 0)

    def test_can_creep_past_an_angled_stopped_car_on_clear_road(self):
        self.frame = np.full((120, 160, 3), 75, dtype=np.uint8)
        stopped = OpponentReading(valid=True, range_m=0.85, longitudinal_m=0.85, track_gap_m=0.85,
                                  relative_heading_rad=math.pi / 3, length_m=0.58, width_m=0.31)
        action = self.drive(stopped, speed=0.0, action=Action(0.0, 5.0))
        self.assertNotEqual(action.steering_rad, 0)
        self.assertGreater(action.target_speed_mps, 0)
        self.assertLessEqual(action.target_speed_mps, 0.6)

    def test_does_not_steer_into_the_occupied_lane_on_a_bend(self):
        x = np.arange(1.0, 3.0, 0.25)
        center = 0.35 * x
        leader = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6,
                                 track_closing_speed_mps=2, length_m=0.58, width_m=0.31)
        on_left = OpponentReading(valid=True, range_m=2.4, longitudinal_m=2.0, lateral_m=1.28,
                                  track_gap_m=2.3, relative_heading_rad=2 * math.atan(0.35),
                                  length_m=0.58, width_m=0.31)
        with (patch("participants.opponent_guard._centerline", return_value=(x, center)),
              patch("participants.opponent_guard._passing_steering", side_effect=lambda obs, side, x, y: 0.2 * side)):
            action = self.drive(leader, on_left, action=Action(0.0, 5.0))
        self.assertLessEqual(action.steering_rad, 0)

    def test_pass_requires_visible_clear_road_and_only_speeds_up_with_lateral_clearance(self):
        self.frame = np.full((120, 160, 3), 75, dtype=np.uint8)
        leader = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6,
                                 track_closing_speed_mps=2, length_m=0.58, width_m=0.31)
        base = Action(0.0, 5.0)
        pulling_out = self.drive(leader, action=base)
        self.assertGreater(pulling_out.steering_rad, 0)
        self.assertEqual(pulling_out.target_speed_mps, 2)
        clear = OpponentReading(valid=True, range_m=1.7, longitudinal_m=1.6, lateral_m=-0.65,
                                track_gap_m=1.6, track_closing_speed_mps=2, length_m=0.58, width_m=0.31)
        self.assertEqual(self.drive(clear, action=base).target_speed_mps, 5)
        passing_speed = self.drive(clear, action=Action(0.0, 2.5)).target_speed_mps
        self.assertGreater(passing_speed, 2.5)
        self.assertLessEqual(passing_speed, 4.1)
        self.assertIs(self.drive(action=base), base)

    def test_pass_avoids_the_corner_of_a_diagonally_stopped_car(self):
        self.frame = np.full((120, 160, 3), 75, dtype=np.uint8)
        leader = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6,
                                 track_closing_speed_mps=2, length_m=0.58, width_m=0.31)
        diagonal = OpponentReading(valid=True, range_m=2.34, longitudinal_m=2.1, lateral_m=1.03,
                                   track_gap_m=2.1, track_closing_speed_mps=4,
                                   relative_heading_rad=-math.pi / 4, length_m=0.58, width_m=0.31)
        action = self.drive(leader, diagonal, action=Action(0.0, 5.0))
        self.assertLess(action.steering_rad, 0)

    def test_solo_invalid_behind_distant_or_outside_lane_leaves_action_alone(self):
        close = OpponentReading(valid=True, range_m=2, longitudinal_m=2, track_gap_m=2)
        self.assertIs(self.drive(close, phase="practice"), self.base_action)
        self.assertIs(self.drive(), self.base_action)
        for car in (
            OpponentReading(range_m=2, longitudinal_m=2, track_gap_m=2),
            OpponentReading(valid=True, range_m=2, longitudinal_m=-2, track_gap_m=-2),
            OpponentReading(valid=True, range_m=9, longitudinal_m=9, track_gap_m=9),
            OpponentReading(valid=True, range_m=2, longitudinal_m=1.7, track_gap_m=1.7, lateral_m=1),
        ):
            with self.subTest(car=car):
                self.assertIs(self.drive(car), self.base_action)
