"""Research-only entry points using lightweight Rookie plus two-frame image motion."""

from dataclasses import replace
from functools import lru_cache
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from simulation.grand_prix.policy import Observation

from .rookie_policy import Driver as Rookie
from .worker_policy import Driver as Worker


_WIDTH = 80
_FOCAL = _WIDTH / (2 * math.tan(math.radians(102.7 / 2)))
_RADIUS = 8
_PATCH = 20
_OFFSET = 17
_CENTERS = (_WIDTH // 2 - _OFFSET, _WIDTH // 2 + _OFFSET)


@lru_cache(maxsize=2)
def _sample_grid(height: int, width: int):
    rows = (height * np.linspace(0.425, 0.47, 6)).astype(int)
    columns = ((2 * np.arange(_WIDTH) + 1) * width) // (2 * _WIDTH)
    return rows[:, None], columns


def _gradient(frame: np.ndarray) -> np.ndarray:
    rows, columns = _sample_grid(*frame.shape[:2])
    profile = frame[rows, columns, 1].astype(np.float32)
    return profile[:, 1:] - profile[:, :-1]


def _shift(previous: np.ndarray, current: np.ndarray, center: int) -> float | None:
    start = center - _PATCH // 2
    template = previous[:, start:start + _PATCH]
    energy = float(np.einsum("ij,ij->", template, template))
    if energy < 4 * template.size:
        return None
    search = current[:, start - _RADIUS:start + _PATCH + _RADIUS]
    windows = sliding_window_view(search, _PATCH, axis=1)
    window_energy = np.einsum("ijk,ijk->j", windows, windows)
    correlation = np.einsum("ik,ijk->j", template, windows) / np.sqrt(np.maximum(1, energy * window_energy))
    peak = int(correlation.argmax())
    if not 0 < peak < 2 * _RADIUS or correlation[peak] < 0.60:
        return None
    before, best, after = correlation[peak - 1:peak + 2]
    curvature = 2 * best - before - after
    if curvature < 0.06:
        return None
    return peak - _RADIUS + float(0.5 * (after - before) / curvature)


class CameraMotion:
    def reset(self) -> None:
        self.previous = self.key = None

    def __init__(self) -> None:
        self.reset()

    def update(self, observation: Observation) -> tuple[float, float]:
        frame = observation.frame
        key = (observation.phase, observation.tick, frame.shape)
        current = _gradient(frame)
        previous, previous_key = self.previous, self.key
        self.previous, self.key = current, key
        if previous_key != (observation.phase, observation.tick - 1, frame.shape):
            return 0.0, 0.0
        left = _shift(previous, current, _CENTERS[0])
        right = _shift(previous, current, _CENTERS[1])
        if left is None or right is None:
            return 0.0, 0.0
        # Positive steering turns left, which shifts stationary features right.
        yaw_delta = (left + right) / (2 * _FOCAL * (1 + (_OFFSET / _FOCAL) ** 2))
        expansion = (right - left) / (2 * _OFFSET)
        return yaw_delta, expansion


class YawDrive(Worker):
    expansion_gain = 0.0

    def load(self, weights_dir) -> None:
        self.motion = CameraMotion()
        super().load(weights_dir)
        if not isinstance(self.policy, Rookie):
            raise ValueError("The camera-motion experiment requires the Rookie checkpoint")
        for height, width in ((240, 320), (120, 160)):
            frame = np.full((height, width, 3), (20, 100, 20), dtype=np.uint8)
            frame[:, width // 4:3 * width // 4] = 90
            for tick in range(2):
                self.drive(Observation(frame, 4.0, tick, "practice"))
        self.motion.reset()

    def _drive(self, observation):
        action = super()._drive(observation)
        yaw_delta, expansion = self.motion.update(observation)
        if not (yaw_delta or expansion) or action.target_speed_mps <= 0.0:
            return action
        steer = max(-0.4, min(0.4, action.steering_rad - 0.17 * yaw_delta))
        # Expansion is apparent approach to visible texture, not another car's relative velocity.
        turn = min(1.0, abs(action.steering_rad) / 0.12)
        speed = action.target_speed_mps - self.expansion_gain * turn * max(0.0, expansion - 0.10)
        return replace(action, steering_rad=steer, target_speed_mps=max(0.0, speed))


class YawExpansionDrive(YawDrive):
    expansion_gain = 4.0
