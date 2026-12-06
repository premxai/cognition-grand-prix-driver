from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest
from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation

from driver import Drive
from participants import compact_gate_policy, cv_planner, vision_resnet_policy
from participants.vision_resnet_policy import Controller, ControllerConfig, Driver as VisionDriver


def test_pinned_driver_loads_once_and_warms_up(tmp_path, monkeypatch):
    weights = {"format": np.array("gate-lite-v1"), "speed_cap": np.array(8.0)}
    for index, (inputs, outputs) in enumerate(zip((3, 12, 24), (12, 24, 32))):
        weights[f"lite.{index}.weight"] = np.zeros((9 * inputs, outputs), np.float32)
        weights[f"lite.{index}.bias"] = np.zeros(outputs, np.float32)
    for index, (inputs, outputs) in enumerate(zip((770, 96, 32), (96, 32, 2))):
        weights[f"head.{2 * index}.weight"] = np.zeros((inputs, outputs), np.float32)
        weights[f"head.{2 * index}.bias"] = np.zeros(outputs, np.float32)
    weights["head.4.bias"][:] = [0.0, 0.5]
    checkpoint = tmp_path / compact_gate_policy.CHECKPOINT
    np.savez(checkpoint, **weights)
    monkeypatch.setattr(compact_gate_policy, "CHECKPOINT_SHA256", sha256(checkpoint.read_bytes()).hexdigest())
    driver = Drive()
    with patch.object(driver, "_warmup_vision", wraps=driver._warmup_vision) as warmup:
        driver.load(tmp_path)
        warmup.assert_called_once()
    observation = Observation(np.zeros((240, 320, 3), np.uint8), 4.0, 0, "practice")
    with patch.object(Path, "read_bytes", side_effect=AssertionError("read during drive")):
        action = driver.drive(observation)
    assert action.steering_rad == 0.0
    assert action.target_speed_mps > 4.0
    checkpoint.write_bytes(b"other revision")
    with pytest.raises(ValueError, match=compact_gate_policy.WEIGHTS_REVISION):
        Drive().load(tmp_path)


def test_fallback_preserves_pit_and_discards_late_prediction(monkeypatch):
    running, release = Event(), Event()
    seen = []

    def predict(self, frame, speed, weights):
        if speed == 3.0:
            running.set()
            assert release.wait(timeout=3.0)
        seen.append((speed, frame[0, 0, 0]))
        return (speed / 10, 0.5)

    monkeypatch.setattr(compact_gate_policy._Inference, "predict", predict)
    driver = Drive()
    driver.policy = VisionDriver()
    driver.policy.controller = Controller(ControllerConfig())
    driver.policy.weights = {}
    driver.policy.speed_cap = 8.0
    inference = driver.policy.inference = driver._make_inference({})
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    situation = RaceSituation(position=1, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                              grip_fraction=1.0, pit_window_open=True, pit_status="approach",
                              pit_requested=False, mandatory_stop_served=False, tyre_compound="hard",
                              compounds_used=("hard",))
    opening = Observation(frame, 3.0, 1, "race", situation=situation)
    try:
        action = driver.drive(opening)
        assert running.wait(timeout=1.0)
        fallback = driver._fallback.drive(opening)
        assert action.steering_rad == fallback.steering_rad
        assert action.target_speed_mps == fallback.target_speed_mps
        assert action.pit_request and action.pit_compound != "hard"

        frame[0, 0, 0] = 200
        while_busy = Observation(frame, 4.0, 2, "practice")
        assert driver.drive(while_busy) == driver._fallback.drive(while_busy)
        assert driver.policy.controller.previous is None
    finally:
        release.set()
    inference._pending.result(timeout=1.0)
    assert seen == [(0.0, 0), (3.0, 80)]

    monkeypatch.setattr(compact_gate_policy, "INFERENCE_BUDGET_S", 1.0)
    fresh = driver.drive(Observation(frame, 5.0, 3, "practice"))
    assert fresh.steering_rad == pytest.approx(0.2)
    assert fresh.target_speed_mps == 4.0
    assert seen[-1] == (5.0, 200)


@pytest.mark.parametrize("steer, expected_steer, expected_speed", [
    (0.02, 0.0, 8.0),
    (-0.02, 0.0, 8.0),
    (0.03, 0.03, 7.9),
    (-0.03, -0.03, 7.9),
    (0.2, 0.2, 6.2),
    (-0.2, -0.2, 6.2),
])
def test_chevron_and_deadband(monkeypatch, steer, expected_steer, expected_speed):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(steer, 8.0))
    driver = Drive(deadband_rad=0.02, slope_mps_per_rad=10.0)
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "practice")
    action = driver.drive(observation)
    assert action.steering_rad == expected_steer
    assert action.target_speed_mps == pytest.approx(expected_speed)


def test_disabled_chevron_is_exact_noop(monkeypatch):
    action = Action(-0.001, 8.1, pit_request=True, pit_compound="medium")
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: action)
    monkeypatch.setattr(compact_gate_policy, "STRAIGHT_SPEED_GAIN", 0.2)
    driver = Drive(deadband_rad=0.0, slope_mps_per_rad=0.0)
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "practice")
    assert driver._straight_speed_gain == 0.0
    assert driver.drive(observation) is action


def test_final_chevron_keeps_guard_steering_and_pit_metadata(monkeypatch):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.01, 8.0))
    driver = Drive(deadband_rad=0.02, slope_mps_per_rad=50.0)

    def guard(obs, action):
        assert action == Action(0.0, 8.0)
        steer = 0.01 if obs.tick == 0 else 0.2
        return Action(steer, 8.0, pit_request=True, pit_compound="medium")

    monkeypatch.setattr(driver._opponent_guard, "apply", guard)
    frame = np.zeros((120, 160, 3), np.uint8)
    assert driver.drive(Observation(frame, 4.0, 0, "race")) == Action(0.01, 8.0, True, "medium")
    assert driver.drive(Observation(frame, 4.0, 1, "race")) == Action(0.2, 0.0, True, "medium")


def test_chevron_does_not_raise_guard_braking(monkeypatch):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.2, 8.0))
    driver = Drive(deadband_rad=0.02, slope_mps_per_rad=10.0)
    leader = OpponentReading(valid=True, range_m=0.7, longitudinal_m=0.7, track_gap_m=0.7,
                             track_closing_speed_mps=4.0, length_m=0.58, width_m=0.31)
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "race", opponents=(leader,))
    assert driver.drive(observation) == Action(0.2, 0.0)


def test_deadband_and_chevron_apply_to_fallback(monkeypatch):
    def unavailable(self, obs):
        raise compact_gate_policy._InferenceUnavailable

    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", unavailable)
    driver = Drive(deadband_rad=0.02, slope_mps_per_rad=10.0)
    monkeypatch.setattr(driver._fallback, "drive", lambda obs: Action(0.02 if obs.tick == 0 else -0.2, 8.0))
    frame = np.zeros((120, 160, 3), np.uint8)
    assert driver.drive(Observation(frame, 4.0, 0, "practice")) == Action(0.0, 8.0)
    action = driver.drive(Observation(frame, 4.0, 1, "practice"))
    assert action.steering_rad == -0.2
    assert action.target_speed_mps == pytest.approx(6.2)


def test_straight_speed_gain_reaches_cap_without_boosting_large_steer():
    controller = Controller(ControllerConfig(), straight_speed_gain=0.12)
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 6.0, 0, "practice")
    assert controller.action(observation, 0.0, 7.2, 8.0).target_speed_mps == 8.0
    for steer in (-0.08, 0.08):
        assert controller.action(observation, steer, 7.2, 8.0).target_speed_mps == 7.2


def test_straight_speed_gain_keeps_preview_and_strike_derating(monkeypatch):
    monkeypatch.setattr(vision_resnet_policy, "_preview_speed", lambda *args: 4.0)
    controller = Controller(ControllerConfig(preview_weight=0.25, strike_derate=0.1), straight_speed_gain=0.2)
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 6.0, 0, "practice",
                              car_state=CarState(track_limit_strikes=1))
    action = controller.action(observation, 0.0, 6.8, 8.0)
    assert action.target_speed_mps == pytest.approx((6.8 * 1.2 * 0.75 + 4.0 * 0.25) * 0.9)


def test_active_chevron_keeps_lap_two_compound_change(monkeypatch):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.2, 8.0))
    driver = Drive(deadband_rad=0.02, slope_mps_per_rad=10.0, straight_speed_gain=0.12)
    situation = RaceSituation(position=1, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                              grip_fraction=1.0, pit_window_open=True, pit_status="approach",
                              pit_requested=False, mandatory_stop_served=False, tyre_compound="hard",
                              compounds_used=("hard",))
    observation = Observation(np.zeros((120, 160, 3), np.uint8), 4.0, 0, "race", situation=situation)
    action = driver.drive(observation)
    assert action.target_speed_mps == pytest.approx(6.2)
    assert action.pit_request and action.pit_compound in {"medium", "soft"}


@pytest.mark.parametrize("degradation,expected", [(1.0, "medium"), (1.35, "hard")])
def test_compact_starts_soft_and_changes_compound_on_lap_two(monkeypatch, degradation, expected):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.0, 7.0))
    driver = Drive()
    assert driver.choose_starting_tyre({"track_degradation": degradation, "mandatory_pit": True}) == "soft"
    situation = RaceSituation(1, 1, 10, None, None, 1.0, False, "none", False, False,
                              tyre_compound="soft", compounds_used=("soft",), track_degradation=degradation)
    obs = Observation(np.full((240, 320, 3), 80, np.uint8), 7.0, 0, "race", situation=situation)
    assert not driver.drive(obs).pit_request
    action = driver.drive(replace(obs, tick=1, situation=replace(situation, lap=2, pit_window_open=True)))
    assert action.pit_request and action.pit_compound == expected


@pytest.mark.parametrize("fallback", [False, True])
def test_compact_shares_one_centerline_per_tick_with_guard(monkeypatch, fallback):
    driver = Drive()
    controller = Controller(ControllerConfig(preview_weight=0.5))

    def base_drive(self, obs):
        if fallback:
            raise compact_gate_policy._InferenceUnavailable
        return controller.action(obs, 0.0, 7.0, 8.0)

    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", base_drive)
    frame = np.full((240, 320, 3), 80, np.uint8)
    leader = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6)
    obs = Observation(frame, 4.0, 0, "race", opponents=(leader,))
    with patch.object(cv_planner, "_centerline", wraps=cv_planner._centerline) as centerline:
        assert driver.drive(obs).steering_rad > 0
        assert centerline.call_count == 1
        driver.drive(replace(obs, tick=1))
        assert centerline.call_count == 2


@pytest.mark.parametrize("steering,expected", [(0.0, 8.0), (-0.2, (8.0 - 0.2) * 0.8)])
def test_compact_scales_only_corner_cap_for_low_grip(monkeypatch, steering, expected):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(steering, 8.0))
    driver = Drive(deadband_rad=0.0, slope_mps_per_rad=1.0)
    situation = RaceSituation(1, 1, 10, None, None, 0.64, False, "none", False, False)
    obs = Observation(np.full((120, 160, 3), 80, np.uint8), 6.0, 0, "race", situation=situation)
    assert driver.drive(obs).target_speed_mps == pytest.approx(expected)
