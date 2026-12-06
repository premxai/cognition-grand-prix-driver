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


def test_road_roi_crops_and_normalizes_each_frame():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:91] = 255
    assert compact_gate_policy.road_roi(frame).shape == (32, 64, 3)
    assert not np.any(compact_gate_policy.road_roi(frame))
    assert not np.any(compact_gate_policy.normalize_roi(compact_gate_policy.road_roi(frame)))

    frame[91:, :160] = (80, 40, 120)
    frame[91:, 160:] = (160, 120, 200)
    roi = compact_gate_policy.normalize_roi(compact_gate_policy.road_roi(frame))
    np.testing.assert_allclose(roi.mean(axis=(0, 1)), 0, atol=1e-4)
    np.testing.assert_allclose(roi.std(axis=(0, 1)), 1, atol=1e-4)


@pytest.mark.parametrize("frame_count", (1, 2))
def test_road_driver_uses_supplied_previous_frame_and_preserves_lap_two_pit(frame_count, tmp_path, monkeypatch):
    monkeypatch.setattr(compact_gate_policy, "INFERENCE_BUDGET_S", 1.0)
    weights = {"format": compact_gate_policy.ROI_FORMAT, "speed_cap": 8.0, "frame_count": frame_count}
    for index, (inputs, outputs) in enumerate(zip((3 * frame_count, 12, 24), (12, 24, 32))):
        weights[f"lite.{index}.weight"] = np.zeros((9 * inputs, outputs), np.float32)
        weights[f"lite.{index}.bias"] = np.zeros(outputs, np.float32)
    for index, (inputs, outputs) in enumerate(zip((1026, 96, 32), (96, 32, 2))):
        weights[f"head.{2 * index}.weight"] = np.zeros((inputs, outputs), np.float32)
        weights[f"head.{2 * index}.bias"] = np.zeros(outputs, np.float32)
    weights["head.4.bias"][1] = 2.0
    np.savez(tmp_path / compact_gate_policy.ROI_CHECKPOINT, **weights)
    driver = compact_gate_policy.RoadCompactGateDriver()
    driver.load(tmp_path)
    current = np.zeros((240, 320, 3), np.uint8)
    current[:, :160] = 255
    previous = current[:, ::-1].copy()
    driver.drive(Observation(current, 4.0, 0, "practice"))
    inference = driver.policy.inference._inference
    if frame_count == 2:
        np.testing.assert_array_equal(inference.image[:, :, :3], inference.image[:, :, 3:])
    situation = RaceSituation(position=1, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                              grip_fraction=1.0, pit_window_open=True, pit_status="approach",
                              pit_requested=False, mandatory_stop_served=False, tyre_compound="hard",
                              compounds_used=("hard",))
    action = driver.drive(Observation(current, 4.0, 1, "race", situation=situation, previous_frame=previous))
    assert action.pit_request and action.pit_compound != "hard"
    assert action.target_speed_mps <= 8.0
    if frame_count == 2:
        np.testing.assert_array_equal(inference.image[:, :, 3:], -inference.image[:, :, :3])
    else:
        assert inference.image.shape[2] == 3
