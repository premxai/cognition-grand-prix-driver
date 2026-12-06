"""Pinned NumPy-only compact gate PPO candidate."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import sqrt
from pathlib import Path
from time import monotonic

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .cv_planner import Driver as CVDriver, RoadPreview, _tick_preview
from .opponent_guard import OpponentGuard
from .vision_resnet_policy import Controller, ControllerConfig, Driver as VisionDriver
from .vision_resnet_policy import STRAIGHT_STEERING_RAD, TUNED_CONTROLLER, _limit_blas_threads
from .worker_policy import Driver

HEIGHT, WIDTH = 32, 48
CHANNELS = (12, 24, 32)
CHECKPOINT = "compact-gate-ppo.weights.npz"
WEIGHTS_REVISION = "c941c7b61063198fdeb3bda6cac1fcc16a6eadb8"
CHECKPOINT_SHA256 = "984f431299fee00b631063a7123023aa13a0fa5032ef6f11a4c507438362bb09"
INFERENCE_BUDGET_S = 0.015
STEERING_DEADBAND_RAD = 0.001665
STEERING_SPEED_SLOPE_MPS_PER_RAD = 0.902687
STRAIGHT_SPEED_GAIN = 0.099698


@lru_cache(maxsize=8)
def _resize_index(height, width):
    rows = ((2 * np.arange(HEIGHT) + 1) * height) // (2 * HEIGHT)
    cols = ((2 * np.arange(WIDTH) + 1) * width) // (2 * WIDTH)
    return rows[:, None], cols


class _Inference:
    def __init__(self):
        self.image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
        self.features = np.empty(HEIGHT // 8 * (WIDTH // 8) * CHANNELS[-1] + 2, dtype=np.float32)

    def predict(self, frame, speed_mps, weights):
        np.divide(frame[_resize_index(*frame.shape[:2])], np.float32(255), out=self.image)
        x = self.image
        for i in range(len(CHANNELS)):
            padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
            windows = sliding_window_view(padded, (3, 3), axis=(0, 1))[::2, ::2]
            patches = windows.transpose(0, 1, 3, 4, 2).reshape(*windows.shape[:2], -1)
            x = patches @ weights[f"lite.{i}.weight"] + weights[f"lite.{i}.bias"]
            np.maximum(x, 0, out=x)
        self.features[:-2] = x.ravel()
        s_norm = speed_mps / 8.0
        self.features[-2:] = s_norm, s_norm * s_norm
        x = self.features
        for i in (0, 2, 4):
            x = x @ weights[f"head.{i}.weight"] + weights[f"head.{i}.bias"]
            if i != 4:
                np.maximum(x, 0, out=x)
        return x


class _InferenceUnavailable(Exception):
    pass


class _BudgetedInference:
    def __init__(self, weights):
        self._inference = _Inference()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending = None
        self._executor.submit(
            self._inference.predict, np.zeros((240, 320, 3), dtype=np.uint8), 0.0, weights,
        ).result()

    def predict(self, frame, speed_mps, weights):
        deadline = monotonic() + INFERENCE_BUDGET_S
        if self._pending is not None and not self._pending.done():
            raise _InferenceUnavailable
        self._pending = self._executor.submit(self._inference.predict, frame.copy(), speed_mps, weights)
        try:
            result = self._pending.result(timeout=max(0.0, deadline - monotonic()))
        except TimeoutError:
            raise _InferenceUnavailable from None
        if monotonic() >= deadline:
            raise _InferenceUnavailable
        return result


class CompactGateDriver(Driver):
    _straight_speed_gain = 0.0

    def _make_inference(self, weights):
        return _Inference()

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Stage {CHECKPOINT} from weights revision {WEIGHTS_REVISION}")
        payload = (weights_dir / CHECKPOINT).read_bytes()
        if sha256(payload).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError(f"{CHECKPOINT} does not match weights revision {WEIGHTS_REVISION}")
        _limit_blas_threads()
        policy = VisionDriver(self._vision_controller)
        with np.load(BytesIO(payload), allow_pickle=False) as checkpoint:
            policy.speed_cap = float(checkpoint["speed_cap"].item())
            policy.weights = {name: np.ascontiguousarray(checkpoint[name], dtype=np.float32)
                              for name in checkpoint.files if name not in {"format", "speed_cap"}}
        policy.inference = self._make_inference(policy.weights)
        policy.controller = Controller(self._vision_controller, straight_speed_gain=self._straight_speed_gain)
        self.policy = policy
        self._opponent_guard = OpponentGuard()
        self._warmup_vision()


class BudgetedCompactGateDriver(CompactGateDriver):
    _fallback = CVDriver()
    _planned_pit_lap = 2

    def __init__(
        self,
        vision_controller: ControllerConfig = TUNED_CONTROLLER,
        *,
        deadband_rad: float | None = None,
        slope_mps_per_rad: float | None = None,
        straight_speed_gain: float | None = None,
    ) -> None:
        super().__init__(vision_controller)
        self.deadband_rad = STEERING_DEADBAND_RAD if deadband_rad is None else deadband_rad
        self.slope_mps_per_rad = STEERING_SPEED_SLOPE_MPS_PER_RAD if slope_mps_per_rad is None else slope_mps_per_rad
        if straight_speed_gain is None:
            straight_speed_gain = 0.0 if deadband_rad == slope_mps_per_rad == 0.0 else STRAIGHT_SPEED_GAIN
        self._straight_speed_gain = straight_speed_gain
        self._opponent_guard.pass_speed_limit = 7.5

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        self._opponent_guard.pass_speed_limit = 7.5

    def _make_inference(self, weights):
        self._fallback.drive(Observation(np.full((240, 320, 3), 80, dtype=np.uint8), 0.0, 0, "practice"))
        return _BudgetedInference(weights)

    def _drive(self, observation: Observation) -> Action:
        try:
            action = super()._drive(observation)
        except _InferenceUnavailable:
            action = self._fallback.drive(observation)
        if 0.0 < abs(action.steering_rad) <= self.deadband_rad:
            return replace(action, steering_rad=0.0)
        return action

    def drive(self, observation: Observation) -> Action:
        token = _tick_preview.set(RoadPreview(observation.frame))
        try:
            action = super().drive(observation)
        finally:
            _tick_preview.reset(token)
        if self.slope_mps_per_rad == 0.0:
            return action
        excess_steering = max(0.0, abs(action.steering_rad) - self.deadband_rad)
        cap = max(0.0, 8.0 - self.slope_mps_per_rad * excess_steering)
        grip = getattr(observation.situation, "grip_fraction", 1.0)
        if grip is not None and grip < 1.0 and excess_steering > 0.0:
            corner_weight = min(1.0, excess_steering / STRAIGHT_STEERING_RAD)
            cap *= 1.0 - corner_weight * (1.0 - sqrt(max(0.0, grip)))
        if action.target_speed_mps > cap:
            return replace(action, target_speed_mps=cap)
        return action
