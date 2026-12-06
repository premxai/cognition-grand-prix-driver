"""Pinned NumPy-only compact gate PPO candidate."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Observation

from .cv_planner import Driver as CVDriver
from .opponent_guard import OpponentGuard
from .vision_resnet_policy import (
    SPEED_SCALE, STEER_SCALE, Controller, Driver as VisionDriver, _limit_blas_threads,
)
from .worker_policy import Driver

HEIGHT, WIDTH = 32, 48
CHANNELS = (12, 24, 32)
CHECKPOINT = "compact-gate-ppo.weights.npz"
WEIGHTS_REVISION = "c941c7b61063198fdeb3bda6cac1fcc16a6eadb8"
CHECKPOINT_SHA256 = "984f431299fee00b631063a7123023aa13a0fa5032ef6f11a4c507438362bb09"
INFERENCE_BUDGET_S = 0.015
ROI_WIDTH = 64
ROI_FORMAT = "gate-lite-road-v1"
ROI_CHECKPOINT = "compact-gate-road.weights.npz"
ROI_MIN_STD = np.float32(0.05)


@lru_cache(maxsize=8)
def _resize_index(height, width, crop=0, target_width=WIDTH):
    rows = crop + ((2 * np.arange(HEIGHT) + 1) * (height - crop)) // (2 * HEIGHT)
    cols = ((2 * np.arange(target_width) + 1) * width) // (2 * target_width)
    return rows[:, None], cols


def road_roi(frame):
    height, width = frame.shape[:2]
    return frame[_resize_index(height, width, height * 38 // 100, ROI_WIDTH)]


def normalize_roi(roi):
    image = roi.astype(np.float32) / np.float32(255)
    image -= image.mean(axis=(0, 1), keepdims=True)
    image /= np.maximum(np.sqrt(np.square(image).mean(axis=(0, 1), keepdims=True)), ROI_MIN_STD)
    return image


class _Inference:
    def __init__(self, width=WIDTH, frame_count=1):
        self.frame_count = frame_count
        self.image = np.empty((HEIGHT, width, 3 * frame_count), dtype=np.float32)
        self.features = np.empty(HEIGHT // 8 * (width // 8) * CHANNELS[-1] + 2, dtype=np.float32)

    def predict(self, frame, speed_mps, weights):
        np.divide(frame[_resize_index(*frame.shape[:2])], np.float32(255), out=self.image)
        return self._action(speed_mps, weights)

    def _action(self, speed_mps, weights):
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


class RoadInference(_Inference):
    def __init__(self, frame_count):
        super().__init__(ROI_WIDTH, frame_count)

    def predict(self, frame, speed_mps, weights, previous_frame=None):
        current = normalize_roi(road_roi(frame))
        self.image[:, :, :3] = current
        if self.frame_count == 2:
            self.image[:, :, 3:] = current if previous_frame is None else normalize_roi(road_roi(previous_frame))
        return self._action(speed_mps, weights)


class _RoadPolicy(VisionDriver):
    def drive(self, observation):
        steer, speed = self.inference.predict(
            observation.frame, observation.speed_mps, self.weights, observation.previous_frame,
        )
        return self.controller.action(
            observation,
            float(np.clip(steer, -1, 1)) * STEER_SCALE,
            float(np.clip(speed * SPEED_SCALE, 0.5, self.speed_cap)),
            self.speed_cap,
        )


class _InferenceUnavailable(Exception):
    pass


class _BudgetedInference:
    def __init__(self, weights, inference=None):
        self._inference = _Inference() if inference is None else inference
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending = None
        self._executor.submit(
            self._inference.predict, np.zeros((240, 320, 3), dtype=np.uint8), 0.0, weights,
        ).result()

    def predict(self, frame, speed_mps, weights, previous_frame=None):
        deadline = monotonic() + INFERENCE_BUDGET_S
        if self._pending is not None and not self._pending.done():
            raise _InferenceUnavailable
        previous = (previous_frame.copy(),) if self._inference.frame_count == 2 and previous_frame is not None else ()
        self._pending = self._executor.submit(self._inference.predict, frame.copy(), speed_mps, weights, *previous)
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
        self._install_policy(policy, self._make_inference(policy.weights))

    def _install_policy(self, policy, inference):
        policy.inference = inference
        policy.controller = Controller(self._vision_controller)
        self.policy = policy
        self._opponent_guard = OpponentGuard()
        self._warmup_vision()


class BudgetedCompactGateDriver(CompactGateDriver):
    _fallback = CVDriver()

    def _make_inference(self, weights):
        return self._budgeted_inference(weights)

    def _budgeted_inference(self, weights, inference=None):
        self._fallback.drive(Observation(np.full((240, 320, 3), 80, dtype=np.uint8), 0.0, 0, "practice"))
        return _BudgetedInference(weights, inference)

    def _drive(self, observation):
        try:
            return super()._drive(observation)
        except _InferenceUnavailable:
            return self._fallback.drive(observation)


class RoadCompactGateDriver(BudgetedCompactGateDriver):
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Stage {ROI_CHECKPOINT} in weights_dir")
        _limit_blas_threads()
        policy = _RoadPolicy(self._vision_controller)
        with np.load(Path(weights_dir) / ROI_CHECKPOINT, allow_pickle=False) as checkpoint:
            if checkpoint["format"].item() != ROI_FORMAT:
                raise ValueError(f"Expected a {ROI_FORMAT} checkpoint")
            frame_count = checkpoint["frame_count"].item()
            if frame_count not in (1, 2):
                raise ValueError("Expected one or two input frames")
            policy.speed_cap = float(checkpoint["speed_cap"].item())
            if not 0.5 <= policy.speed_cap <= SPEED_SCALE:
                raise ValueError("Invalid compact road speed cap")
            policy.weights = {name: np.ascontiguousarray(checkpoint[name], dtype=np.float32)
                              for name in checkpoint.files if name not in {"format", "speed_cap", "frame_count"}}
        inference = self._budgeted_inference(policy.weights, RoadInference(frame_count))
        self._install_policy(policy, inference)
