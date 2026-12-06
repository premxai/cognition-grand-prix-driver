"""Unit tests for the bird's-eye view (BEV) policy, mask modes, and worker integration."""

from pathlib import Path
import time

import numpy as np
import pytest

from simulation.grand_prix.policy import CarState, Observation, RaceSituation

from participants.bev_policy import (
    BEV_H,
    BEV_W,
    CHECKPOINT,
    MODES,
    Driver as BevDriver,
    bev_grid,
    bev_projection,
    project_to_bev,
)
from participants.bev_train import BevDrivingNet, export_weights, verify_export_parity
from participants.worker_policy import Driver as WorkerDriver


def test_bev_grid_and_projection_symmetry() -> None:
    F, L = bev_grid()
    assert F.shape == (BEV_H, BEV_W)
    assert L.shape == (BEV_H, BEV_W)
    assert np.all(np.diff(F[:, 0]) > 0)
    assert np.allclose(L, -L[:, ::-1], atol=1e-5)
    _, valid = bev_projection(240, 320)
    assert valid.shape == (BEV_H, BEV_W)
    assert valid.mean() > 0.7


@pytest.mark.parametrize("mode", MODES)
def test_export_and_numpy_parity(tmp_path: Path, mode: str) -> None:
    model = BevDrivingNet(mode=mode, aux_mask=(mode == "rgb"))
    weights_path = export_weights(model, tmp_path / CHECKPOINT, speed_cap=8.0)
    assert weights_path.stat().st_size < 25 * 1024 * 1024
    err = verify_export_parity(model, weights_path, tol=1e-4)
    assert err < 1e-4


def test_worker_loads_bev_and_handles_pits(tmp_path: Path) -> None:
    model = BevDrivingNet(mode="learned_mask")
    export_weights(model, tmp_path / CHECKPOINT, speed_cap=8.0)

    driver = WorkerDriver()
    driver.load(tmp_path)
    assert isinstance(driver.policy, BevDriver)
    assert driver.policy.mode == "learned_mask"

    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    situation = RaceSituation(
        position=1,
        lap=2,
        total_laps=10,
        gap_ahead_m=None,
        gap_behind_m=5.0,
        grip_fraction=0.9,
        pit_window_open=True,
        pit_status="none",
        pit_requested=False,
        mandatory_stop_served=False,
    )
    obs = Observation(frame, 4.0, 10, "race", situation=situation, car_state=CarState(tyre_wear=0.2))
    action = driver.drive(obs)
    assert -0.4 <= action.steering_rad <= 0.4
    assert 0.5 <= action.target_speed_mps <= 8.0
    assert action.pit_request is True
    assert action.pit_compound in ("hard", "medium", "soft")


def test_bev_inference_latency(tmp_path: Path) -> None:
    model = BevDrivingNet(mode="learned_mask")
    export_weights(model, tmp_path / CHECKPOINT, speed_cap=8.0)
    driver = WorkerDriver()
    driver.load(tmp_path)
    frame = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    obs = Observation(frame, 5.0, 5, "race")
    times_ms = []
    for tick in range(50):
        obs = Observation(frame, 5.0, tick, "race")
        t0 = time.perf_counter()
        driver.drive(obs)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert np.median(times_ms) < 5.0
