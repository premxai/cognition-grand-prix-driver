import unittest
from unittest.mock import patch

import numpy as np

from driver import Drive, drive
from participants.tyre_strategy import (
    choose_pit_compound,
    choose_starting_tyre,
    recommend_pit_action,
)
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation


class TyreStrategyTest(unittest.TestCase):
    def test_starting_tyre_adapts_to_track_degradation(self):
        low_deg_race = {
            "track_length_m": 343.3,
            "total_laps": 10,
            "pit_window_start_lap": 2,
            "pit_window_end_lap": 9,
            "track_degradation": 0.85,
            "track_abrasion": 0.85,
            "mandatory_two_compounds": True,
            "available_compounds": ["soft", "medium", "hard"],
        }
        high_deg_race = {
            "track_length_m": 470.9,
            "total_laps": 10,
            "pit_window_start_lap": 2,
            "pit_window_end_lap": 9,
            "track_degradation": 1.35,
            "track_abrasion": 1.25,
            "mandatory_two_compounds": True,
            "available_compounds": ["soft", "medium", "hard"],
        }
        self.assertIn(choose_starting_tyre(low_deg_race), ("soft", "medium"))
        self.assertIn(choose_starting_tyre(high_deg_race), ("medium", "hard"))
        self.assertNotEqual(choose_starting_tyre(low_deg_race), "hard")
        self.assertNotEqual(choose_starting_tyre(high_deg_race), "soft")
        self.assertEqual(drive.choose_starting_tyre(high_deg_race), "soft")

    def test_worker_lap_two_tyre_plan_and_unavailable_compounds(self):
        for degradation, available, expected_start, expected_stop in (
            (0.85, ("soft", "medium", "hard"), "soft", "medium"),
            (1.0, ("soft", "medium", "hard"), "soft", "medium"),
            (1.25, ("soft", "medium", "hard"), "soft", "hard"),
            (1.0, ("soft", "hard"), "soft", "hard"),
            (1.25, ("soft", "medium"), "soft", "medium"),
            (1.0, ("medium", "hard"), "medium", "hard"),
        ):
            with self.subTest(degradation=degradation, available=available):
                worker = Drive()
                start = worker.choose_starting_tyre({
                    "track_length_m": 345.319,
                    "track_degradation": degradation,
                    "available_compounds": available,
                })
                self.assertEqual(start, expected_start)
                frame = np.zeros((16, 16, 3), dtype=np.uint8)
                base_action = Action(0.03, 4.0)
                with patch.object(worker, "_drive", return_value=base_action):
                    for tick, lap, open_window, expected in (
                        (0, 1, False, base_action),
                        (1, 2, False, base_action),
                        (2, 2, True, Action(0.03, 4.0, pit_request=True, pit_compound=expected_stop)),
                    ):
                        situation = RaceSituation(
                            1, lap, 10, None, None, 1.0, open_window, "none", False, False,
                            tyre_compound=start, compounds_used=(start,), track_degradation=degradation,
                        )
                        self.assertEqual(worker.drive(Observation(frame, 4.0, tick, "race",
                                                                  situation=situation)), expected)

    def test_worker_start_falls_back_when_lap_two_is_outside_window(self):
        for pit_window in ((4, 9), (2, 1)):
            with self.subTest(pit_window=pit_window):
                info = {
                    "track_length_m": 4300.0,
                    "pit_window_start_lap": pit_window[0],
                    "pit_window_end_lap": pit_window[1],
                }
                self.assertEqual(Drive().choose_starting_tyre(info), choose_starting_tyre(info))

    def test_pit_compound_satisfies_two_compound_rule(self):
        next_compound = choose_pit_compound(
            current_compound="soft",
            compounds_used=("soft",),
            remaining_laps=6,
            track_degradation=1.35,
            total_laps=10,
            two_compound_satisfied=False,
        )
        self.assertIn(next_compound, ("medium", "hard"))

    def test_recommend_pit_action_serves_stop_when_window_opens(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        worn_situation = RaceSituation(
            2, 4, 10, 2.0, 3.0, 0.72, True, "pending", False, False,
            tyre_compound="soft", tyre_age_laps=3.5, compounds_used=("soft",),
            track_degradation=1.25, track_abrasion=1.15, two_compound_satisfied=False,
        )
        obs = Observation(frame, 5.0, 100, "race", 0.65, situation=worn_situation,
                          car_state=CarState(0.0, 0.65, 0, "soft"))
        pit, compound = recommend_pit_action(obs)
        self.assertTrue(pit)
        self.assertIn(compound, ("medium", "hard"))

        fresh_situation = RaceSituation(
            2, 2, 10, 2.0, 3.0, 0.98, True, "pending", False, False,
            tyre_compound="medium", tyre_age_laps=1.1, compounds_used=("medium",),
            track_degradation=0.85, track_abrasion=0.85, two_compound_satisfied=False,
        )
        obs_fresh = Observation(frame, 5.0, 20, "race", 0.15, situation=fresh_situation,
                                car_state=CarState(0.0, 0.15, 0, "medium"))
        pit, compound = recommend_pit_action(obs_fresh)
        self.assertTrue(pit)
        self.assertNotEqual(compound, "medium")

        closed_situation = RaceSituation(
            2, 1, 10, 2.0, 3.0, 0.98, False, "none", False, False,
            tyre_compound="medium", tyre_age_laps=0.5, compounds_used=("medium",),
            two_compound_satisfied=False,
        )
        obs_closed = Observation(frame, 5.0, 5, "race", 0.05, situation=closed_situation,
                                 car_state=CarState(0.0, 0.05, 0, "medium"))
        self.assertEqual(recommend_pit_action(obs_closed), (False, None))

    def test_pit_compound_uses_actual_track_length(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        situation = RaceSituation(
            2, 5, 10, 2.0, 3.0, 0.72, True, "pending", False, False,
            tyre_compound="medium", tyre_age_laps=4.5, compounds_used=("medium",),
            track_degradation=1.0, track_abrasion=1.0, two_compound_satisfied=False,
        )
        obs = Observation(frame, 5.0, 100, "race", 0.75, situation=situation,
                          car_state=CarState(0.0, 0.75, 0, "medium"))
        # Short track favors soft for remaining 5 laps; very long track favors hard.
        _, short_pick = recommend_pit_action(obs, track_length_m=220.0)
        _, long_pick = recommend_pit_action(obs, track_length_m=650.0)
        self.assertEqual(short_pick, "soft")
        self.assertEqual(long_pick, "hard")


if __name__ == "__main__":
    unittest.main()
