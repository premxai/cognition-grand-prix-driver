from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simulation.grand_prix.policy import Observation

from driver import Drive
from participants import compact_gate_policy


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
