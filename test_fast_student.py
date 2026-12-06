"""Unit tests for the teacher-distilled ultra-fast pure-NumPy student driver."""

from pathlib import Path

import numpy as np
import pytest

from participants.fast_student_policy import (
    ARCH_PRESETS,
    CHECKPOINT,
    Driver as FastStudentDriver,
)
from participants.worker_policy import Driver as WorkerDriver
from simulation.grand_prix.policy import CarState, Observation, RaceSituation


@pytest.mark.parametrize("preset", ["tiny-48x72", "small-64x96", "resnet10-64x96"])
def test_student_export_and_worker_roundtrip(tmp_path: Path, preset: str) -> None:
    torch = pytest.importorskip("torch")
    from participants.fast_student_train import (
        FastStudentNet,
        export_student_weights,
        verify_student_export,
    )

    torch.manual_seed(0)
    arch = ARCH_PRESETS[preset]
    model = FastStudentNet(arch)
    wpath = export_student_weights(model, tmp_path, speed_cap=8.0)
    assert wpath.name == CHECKPOINT
    assert wpath.stat().st_size < 25 * 1024 * 1024
    assert verify_student_export(model, wpath) < 1e-4

    worker = WorkerDriver()
    worker.load(tmp_path)
    assert isinstance(worker.policy, FastStudentDriver)

    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    situation = RaceSituation(
        position=1,
        lap=2,
        total_laps=10,
        gap_ahead_m=None,
        gap_behind_m=5.0,
        grip_fraction=0.95,
        pit_window_open=True,
        pit_status="none",
        pit_requested=False,
        mandatory_stop_served=False,
    )
    act = worker.drive(Observation(frame, 4.0, 10, "race", situation=situation, car_state=CarState(tyre_wear=0.1)))
    assert np.isfinite(act.steering_rad)
    assert np.isfinite(act.target_speed_mps)
    assert act.pit_request is True
