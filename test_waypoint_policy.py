import pytest
from hashlib import sha256

import numpy as np
from simulation.grand_prix.policy import Observation, RaceSituation

from participants import compact_gate_policy, waypoint_policy
from participants.waypoint_policy import WaypointConfig, WaypointDriver, geometry_targets

DISTANCES = np.asarray((1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0), np.float32)


def _stage(tmp_path, monkeypatch, left=0.0, speed=1.0):
    ppo = {"format": np.array("gate-lite-v1"), "speed_cap": np.array(8.0)}
    wp = {"format": np.array("waypoint-heads-v1"), "distances": DISTANCES}
    for index, (inputs, outputs) in enumerate(zip((3, 12, 24), (12, 24, 32))):
        for weights, prefix in ((ppo, "lite"), (wp, "wp.lite")):
            weights[f"{prefix}.{index}.weight"] = np.zeros((9 * inputs, outputs), np.float32)
            weights[f"{prefix}.{index}.bias"] = np.zeros(outputs, np.float32)
    for index, (inputs, outputs) in enumerate(zip((770, 96, 32), (96, 32, 2))):
        ppo[f"head.{2 * index}.weight"] = np.zeros((inputs, outputs), np.float32)
        ppo[f"head.{2 * index}.bias"] = np.zeros(outputs, np.float32)
    ppo["head.4.bias"][:] = [0.0, 0.5]
    for index, (inputs, outputs) in enumerate(zip((768, 128, 64), (128, 64, 28))):
        wp[f"wp.head.{2 * index}.weight"] = np.zeros((inputs, outputs), np.float32)
        wp[f"wp.head.{2 * index}.bias"] = np.zeros(outputs, np.float32)
    wp["wp.head.4.bias"][9:18] = left
    wp["wp.head.4.bias"][18:] = speed
    np.savez(tmp_path / compact_gate_policy.CHECKPOINT, **ppo)
    np.savez(tmp_path / waypoint_policy.WAYPOINT_CHECKPOINT, **wp)
    monkeypatch.setattr(compact_gate_policy, "CHECKPOINT_SHA256",
                        sha256((tmp_path / compact_gate_policy.CHECKPOINT).read_bytes()).hexdigest())
    monkeypatch.setattr(waypoint_policy, "WAYPOINT_CHECKPOINT_SHA256",
                        sha256((tmp_path / waypoint_policy.WAYPOINT_CHECKPOINT).read_bytes()).hexdigest())


def test_speed_profile_sets_target_and_pit_survives(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, speed=1.0)
    driver = WaypointDriver(WaypointConfig(steer_weight=1.0, ceiling=False, decel_mps2=0.0))
    driver.load(tmp_path)
    frame = np.zeros((240, 320, 3), np.uint8)
    action = driver.drive(Observation(frame, 6.0, 0, "practice"))
    assert action.steering_rad == 0.0
    assert action.target_speed_mps == 8.0
    situation = RaceSituation(position=1, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                              grip_fraction=0.9, pit_window_open=True, pit_status="none", pit_requested=False,
                              mandatory_stop_served=False)
    pit = driver.drive(Observation(frame, 6.0, 1, "race", situation=situation))
    assert pit.pit_request and pit.pit_compound


def test_geometry_brakes_for_slow_corner_and_steers_toward_line():
    k = len(DISTANCES)
    output = np.zeros(3 * k + 1, np.float32)
    output[k:2 * k] = 0.5
    output[2 * k:] = 1.0
    output[2 * k + 4] = 3.0 / 8.0
    steer, target = geometry_targets(output, DISTANCES, 8.0, WaypointConfig())
    assert steer > 0.0
    assert target < 8.0
    assert abs(target - np.sqrt(9.0 + 2 * 4.0 * (5.0 - 2.0))) < 1e-4


def test_ceiling_never_raises_ppo_speed_and_rate_limits_braking(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, speed=0.25)
    driver = WaypointDriver(WaypointConfig())
    driver.load(tmp_path)
    frame = np.zeros((240, 320, 3), np.uint8)
    driver._last_target = (0, 8.0)
    action = driver.drive(Observation(frame, 6.0, 1, "practice"))
    assert action.target_speed_mps == pytest.approx(8.0 - 4.0 * 0.05)
    action = driver.drive(Observation(frame, 6.0, 5, "practice"))
    assert action.target_speed_mps <= 2.0 + 1e-6


def test_braking_limiter_starts_from_commanded_speed(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, speed=0.25)
    driver = WaypointDriver(WaypointConfig())
    driver.load(tmp_path)
    frame = np.zeros((240, 320, 3), np.uint8)
    driver._last_target = (0, 8.0)
    action = driver.drive(Observation(frame, 6.0, 1, "practice"))
    assert driver._last_target == (1, action.target_speed_mps)
