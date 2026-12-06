"""Pinned NumPy-only compact gate PPO candidate."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .cv_planner import Driver as CVDriver, RoadPreview, STOCK_CAMERA_SHAPE, _tick_preview
from .opponent_guard import OpponentGuard
from .vision_resnet_policy import Controller, ControllerConfig, Driver as VisionDriver
from .vision_resnet_policy import TUNED_CONTROLLER, _limit_blas_threads
from .worker_policy import Driver

HEIGHT, WIDTH = 32, 48
CHANNELS = (12, 24, 32)
CHECKPOINT = "compact-gate-ppo.weights.npz"
WEIGHTS_REVISION = "7279de899c72beec39321c4cb441830d210dc34c"
CHECKPOINT_SHA256 = "87fa441dedbea63c5baff80fccc467351b7fab198f7e42f55a7f082f1fc23516"
INFERENCE_BUDGET_S = 0.015
OUTPUT_SPEED_CAP = 8.0
CONTROL_STEP_S = 0.05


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
        policy.controller = Controller(self._vision_controller)
        self.policy = policy
        self._opponent_guard = OpponentGuard()
        self._warmup_vision()


class BudgetedCompactGateDriver(CompactGateDriver):
    _fallback = CVDriver()
    _planned_pit_lap = 2

    def __init__(self, vision_controller: ControllerConfig = TUNED_CONTROLLER, *,
                 a_lat: float = 16.0, decel: float = 5.0, conf_thresh: float = 0.95,
                 v_internal_cap: float = 8.8, pd_gain: float = 0.0,
                 stock_v_internal_cap: float | None = 8.05) -> None:
        super().__init__(replace(vision_controller, internal_speed_cap=v_internal_cap,
                                 stock_internal_speed_cap=stock_v_internal_cap))
        self._stock_calibrated = stock_v_internal_cap is not None
        self.a_lat = a_lat
        self.decel = decel
        self.conf_thresh = conf_thresh
        self.pd_gain = pd_gain
        self._previous_output: tuple[str, int, float] | None = None

    def _make_inference(self, weights):
        self._fallback.drive(Observation(np.full((240, 320, 3), 80, dtype=np.uint8), 0.0, 0, "practice"))
        return _BudgetedInference(weights)

    def _drive(self, observation):
        try:
            return super()._drive(observation)
        except _InferenceUnavailable:
            return self._fallback.drive(observation)

    def drive(self, observation: Observation) -> Action:
        preview = RoadPreview(observation.frame)
        token = _tick_preview.set(preview)
        try:
            action = super().drive(observation)
        finally:
            _tick_preview.reset(token)
        ceiling = OUTPUT_SPEED_CAP
        if not (self._stock_calibrated and observation.frame.shape[:2] == STOCK_CAMERA_SHAPE):
            ceiling = preview.curvature_ceiling(
                observation.speed_mps, a_lat=self.a_lat, decel=self.decel,
                conf_thresh=self.conf_thresh, pd_gain=self.pd_gain, speed_cap=OUTPUT_SPEED_CAP,
            )
            previous = self._previous_output
            reference_speed = min(OUTPUT_SPEED_CAP, observation.speed_mps)
            if previous is not None and previous[:2] == (observation.phase, observation.tick - 1):
                reference_speed = previous[2]
            ceiling = max(ceiling, reference_speed - self.decel * CONTROL_STEP_S)
        speed = min(action.target_speed_mps, ceiling)
        self._previous_output = (observation.phase, observation.tick, speed)
        if action.target_speed_mps > speed:
            return replace(action, target_speed_mps=speed)
        return action
