from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simulation.grand_prix.policy import Action, Observation, OpponentReading, RaceSituation

from driver import Drive
from participants import compact_gate_policy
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


def test_overshoot_reaches_output_cap_without_capping_internal_state():
    ctrl = ControllerConfig(rise_smoothing=0.5)
    normal = Drive(ctrl, v_internal_cap=8.0)
    overshoot = Drive(ctrl, v_internal_cap=9.2)
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    for driver in (normal, overshoot):
        driver.policy = VisionDriver()
        driver.policy.controller = Controller(driver._vision_controller)
        driver.policy.speed_cap = 8.0
        driver.policy.weights = {}
        driver.policy.inference = SimpleNamespace(predict=lambda f, speed, w: (0.0, speed / 8))
        driver.drive(Observation(frame, 6.0, 0, "practice"))
    obs = Observation(frame, 8.0, 1, "practice")
    assert normal.drive(obs).target_speed_mps == 7.0
    assert overshoot.drive(obs).target_speed_mps == 8.0
    assert overshoot.policy.controller.previous.target_speed_mps > 8.0


def test_final_output_keeps_opponent_braking_and_mandatory_pit(monkeypatch):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.0, 8.8))
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    situation = RaceSituation(1, 2, 10, None, None, 1.0, True, "approach", False, False,
                              tyre_compound="soft", compounds_used=("soft",))
    leader = OpponentReading(valid=True, range_m=1.6, longitudinal_m=1.6, track_gap_m=1.6,
                             track_closing_speed_mps=2.0, length_m=0.58)
    driver = Drive(v_internal_cap=8.8)
    assert driver.choose_starting_tyre({"mandatory_pit": True}) == "soft"
    action = driver.drive(Observation(frame, 4.0, 0, "race", situation=situation, opponents=(leader,)))
    assert action.target_speed_mps == 2.0
    assert action.pit_request and action.pit_compound == "medium"


@pytest.mark.parametrize("lap", [2, 3])
def test_pit_compound_respects_race_availability(monkeypatch, lap):
    monkeypatch.setattr(compact_gate_policy.Driver, "_drive", lambda self, obs: Action(0.0, 4.0))
    driver = Drive()
    assert driver.choose_starting_tyre({
        "available_compounds": ("soft", "hard"), "track_degradation": 1.0,
    }) == "soft"
    situation = RaceSituation(1, lap, 10, None, None, 1.0, True, "approach", False, False,
                              tyre_compound="soft", compounds_used=("soft",), track_degradation=1.0)
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    action = driver.drive(Observation(frame, 4.0, 0, "race", situation=situation))
    assert action.pit_request and action.pit_compound == "hard"


def test_curvature_braking_slews_without_raising_the_underlying_action(monkeypatch):
    requested = iter((8.8, 8.8, 8.8, 3.0, 8.8))
    ceilings = iter((8.0, 4.0, 4.0, 4.0, 4.0))
    monkeypatch.setattr(compact_gate_policy.CompactGateDriver, "drive",
                        lambda self, obs: Action(0.0, next(requested)))
    monkeypatch.setattr(compact_gate_policy.RoadPreview, "curvature_ceiling",
                        lambda self, *args, **kwargs: next(ceilings))
    driver = Drive(decel=5.0)
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    speeds = [driver.drive(Observation(frame, 7.0, tick, "practice")).target_speed_mps
              for tick in (0, 1, 2, 3, 5)]
    assert speeds == [8.0, 7.75, 7.5, 3.0, 6.75]


def test_stock_camera_uses_small_overshoot_without_the_hard_preview_ceiling(monkeypatch):
    def unexpected_ceiling(self, *args, **kwargs):
        pytest.fail("stock camera should retain the base soft preview")

    monkeypatch.setattr(compact_gate_policy.RoadPreview, "curvature_ceiling", unexpected_ceiling)
    driver = Drive(ControllerConfig(), v_internal_cap=9.2)
    driver.policy = VisionDriver()
    driver.policy.controller = Controller(driver._vision_controller)
    driver.policy.speed_cap = 8.0
    driver.policy.weights = {}
    driver.policy.inference = SimpleNamespace(predict=lambda f, speed, w: (0.0, speed / 8))
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    assert driver.drive(Observation(frame, 8.0, 0, "practice")).target_speed_mps == 8.0
    assert driver.policy.controller.previous.target_speed_mps == pytest.approx(8.05)
    braking = driver.drive(Observation(frame, 6.0, 1, "practice"))
    assert braking.target_speed_mps < 6.1
