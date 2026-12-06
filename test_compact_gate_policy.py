from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest
from simulation.grand_prix.policy import Observation, RaceSituation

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
