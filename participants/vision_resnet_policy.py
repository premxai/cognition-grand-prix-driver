"""Offline NumPy inference for a truncated ImageNet ResNet-18 (layer3) driving policy."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .cv_planner import _centerline

HEIGHT, WIDTH = 64, 96
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STEER_SCALE, SPEED_SCALE = 0.4, 8.0
PROJ_CHANNELS = 64
SPATIAL_H, SPATIAL_W = 4, 6
FEATURES = SPATIAL_H * SPATIAL_W * PROJ_CHANNELS + 2
HIDDEN1, HIDDEN2 = 256, 64
CHECKPOINT = "vision-resnet.weights.npz"
FORMAT = "resnet18-layer3-v1"
STEM = "conv1"
BLOCKS = (
    ("layer1.0", 64, 64, 1),
    ("layer1.1", 64, 64, 1),
    ("layer2.0", 64, 128, 2),
    ("layer2.1", 128, 128, 1),
    ("layer3.0", 128, 256, 2),
    ("layer3.1", 256, 256, 1),
)


@dataclass(frozen=True)
class ControllerConfig:
    low_speed_gain: float = 1.0
    high_speed_gain: float = 1.0
    steering_smoothing: float = 0.0
    speed_scale: float = 1.0
    rise_smoothing: float = 0.0
    strike_derate: float = 0.0
    preview_weight: float = 0.0
    brake_mps2: float = 4.5
    lateral_mps2: float = 6.0
    side_ray_weight: float = 0.6


TUNED_CONTROLLER = ControllerConfig(
    low_speed_gain=0.9303919502949922,
    high_speed_gain=1.1007927347980109,
    steering_smoothing=0.0036535487607947574,
    speed_scale=1.2067356342651667,
    rise_smoothing=0.10238307352591623,
    strike_derate=0.013151843756201206,
    preview_weight=0.006905692875505305,
    brake_mps2=3.0,
    lateral_mps2=7.995461884930644,
    side_ray_weight=0.5034042737013406,
)


_RAY_SLOPES = np.array([0.0, -0.12, 0.12])


def _preview_speed(frame, current_speed, speed_cap, cfg):
    forward, lateral = _centerline(frame)
    if len(forward) < 5:
        return None
    clear = np.abs(lateral[:, None] - forward[:, None] * _RAY_SLOPES) < 0.75
    distances = np.where(clear, forward[-1], forward[:, None]).min(axis=0)
    distance = distances[0] + cfg.side_ray_weight * (max(distances) - distances[0])
    reaction = 0.5 + 0.2 * current_speed
    available = max(0.0, distance - reaction)
    limit = min(speed_cap, (3.8**2 + 2 * cfg.brake_mps2 * available)**0.5)

    x, y = forward[::4], lateral[::4]
    if len(x) >= 3:
        dx, dy = np.diff(x), np.diff(y)
        segment_lengths = np.hypot(dx, dy)
        curvature = np.abs(np.diff(np.arctan2(dy, dx))) / ((segment_lengths[:-1] + segment_lengths[1:]) / 2)
        bend_speed_sq = cfg.lateral_mps2 / np.maximum(curvature, 1e-4)
        bend_limit = np.sqrt(bend_speed_sq + 2 * cfg.brake_mps2 * np.maximum(0.0, x[1:-1] - reaction))
        limit = min(limit, float(bend_limit.min()))
    return limit


class Controller:
    _RACE_GRIP_MIN_SCALE = 0.72
    _RACE_STRIKE_DERATE = 0.06
    _RACE_STRIKE_MAX = 4
    _RACE_STRIKE_MIN_SCALE = 0.74
    _RECOVERY_SPEED_MPS = 2.2
    _DAMAGE_RECOVERY_TICKS = 30
    _STALL_RECOVERY_TICKS = 25
    _STALL_TRIGGER_TICKS = 6

    def __init__(self, config: ControllerConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.previous: Action | None = None
        self.previous_key: tuple[str, int] | None = None
        self._last_damage: float = 0.0
        self._recovery_ticks: int = 0
        self._stall_ticks: int = 0

    def action(self, observation: Observation, steering: float, speed: float, speed_cap: float) -> Action:
        cfg = self.config
        contiguous = self.previous is not None and self.previous_key == (observation.phase, observation.tick - 1)
        if not contiguous:
            self._last_damage = 0.0
            self._recovery_ticks = 0
            self._stall_ticks = 0

        speed_fraction = min(1.0, max(0.0, observation.speed_mps / SPEED_SCALE))
        gain = cfg.low_speed_gain + speed_fraction * (cfg.high_speed_gain - cfg.low_speed_gain)
        steering = max(-STEER_SCALE, min(STEER_SCALE, steering * gain))
        speed *= cfg.speed_scale
        if cfg.preview_weight:
            preview = _preview_speed(observation.frame, observation.speed_mps, speed_cap, cfg)
            if preview is not None:
                speed += cfg.preview_weight * (preview - speed)
        speed = min(speed_cap, max(0.5, speed))

        is_race = observation.phase == "race"
        if is_race and observation.situation is not None:
            grip = float(observation.situation.grip_fraction)
            if grip < 0.999:
                grip_scale = max(self._RACE_GRIP_MIN_SCALE, math.sqrt(max(0.35, grip)))
                speed *= grip_scale

        if observation.car_state is not None and cfg.strike_derate > 0:
            strikes = max(0, int(observation.car_state.track_limit_strikes))
            if is_race:
                derate = max(cfg.strike_derate, self._RACE_STRIKE_DERATE)
                speed *= max(self._RACE_STRIKE_MIN_SCALE, 1.0 - derate * min(self._RACE_STRIKE_MAX, strikes))
            else:
                speed *= 1.0 - cfg.strike_derate * min(2, strikes)

        if observation.car_state is not None and is_race:
            damage = float(observation.car_state.damage_fraction)
            if contiguous and damage > self._last_damage + 1e-4:
                self._recovery_ticks = max(self._recovery_ticks, self._DAMAGE_RECOVERY_TICKS)
            self._last_damage = damage

        if is_race:
            blocked_ahead = any(
                o.valid and 0.0 < o.longitudinal_m < 3.0 and abs(o.lateral_m) < 0.7
                for o in observation.opponents
            )
            if (
                contiguous
                and self.previous is not None
                and self.previous.target_speed_mps >= 3.0
                and observation.speed_mps < 1.2
                and not blocked_ahead
            ):
                self._stall_ticks += 1
                if self._stall_ticks >= self._STALL_TRIGGER_TICKS:
                    self._recovery_ticks = max(self._recovery_ticks, self._STALL_RECOVERY_TICKS)
                    self._stall_ticks = 0
            else:
                self._stall_ticks = 0

            if self._recovery_ticks > 0:
                self._recovery_ticks -= 1
                speed = min(speed, self._RECOVERY_SPEED_MPS)

        speed = min(speed_cap, max(0.5, speed))
        if contiguous and self.previous is not None:
            smoothing = cfg.steering_smoothing * speed_fraction
            steering += smoothing * (self.previous.steering_rad - steering)
            if speed > self.previous.target_speed_mps:
                speed += cfg.rise_smoothing * (self.previous.target_speed_mps - speed)
        action = Action(steering, speed)
        self.previous, self.previous_key = action, (observation.phase, observation.tick)
        return action


@lru_cache(maxsize=8)
def _resize_indices(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    rows = ((2 * np.arange(HEIGHT) + 1) * height) // (2 * HEIGHT)
    cols = ((2 * np.arange(WIDTH) + 1) * width) // (2 * WIDTH)
    return rows[:, None], cols


def resize_frames(frames: np.ndarray) -> np.ndarray:
    rows, cols = _resize_indices(*frames.shape[-3:-1])
    return frames[..., rows, cols, :]


@lru_cache(maxsize=8)
def _resize_offsets(height: int, width: int) -> np.ndarray:
    rows, cols = _resize_indices(height, width)
    return (rows * width + cols).ravel()


def weight_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}

    def layer(name: str, inputs: int, outputs: int) -> None:
        shapes[f"{name}.weight"] = (inputs, outputs)
        shapes[f"{name}.bias"] = (outputs,)

    layer(STEM, 7 * 7 * 3, 64)
    for name, inputs, outputs, stride in BLOCKS:
        layer(f"{name}.conv1", 9 * inputs, outputs)
        layer(f"{name}.conv2", 9 * outputs, outputs)
        if stride == 2:
            layer(f"{name}.downsample.0", inputs, outputs)
    layer("proj", 256, PROJ_CHANNELS)
    layer("head.0", FEATURES, HIDDEN1)
    layer("head.2", HIDDEN1, HIDDEN2)
    layer("head.4", HIDDEN2, 2)
    return shapes


def _affine(x: np.ndarray, weights: dict[str, np.ndarray], name: str, out: np.ndarray) -> None:
    np.matmul(x, weights[f"{name}.weight"], out=out)
    out += weights[f"{name}.bias"]


class _Conv:
    def __init__(self, shape: tuple[int, int, int], outputs: int, kernel: int, stride: int = 1) -> None:
        height, width, channels = shape
        self.out = np.empty(
            ((height + stride - 1) // stride, (width + stride - 1) // stride, outputs),
            dtype=np.float32,
        )
        h, w, _ = self.out.shape
        self.flat_out = self.out.reshape(h * w, outputs)
        self.stride = stride
        self.pad = pad = kernel // 2
        if pad:
            self.padded = np.zeros((height + 2 * pad, width + 2 * pad, channels), dtype=np.float32)
            self.center = self.padded[pad:-pad, pad:-pad]
            self.windows = sliding_window_view(self.padded, (kernel, kernel), axis=(0, 1))[
                ::stride, ::stride
            ].transpose(0, 1, 3, 4, 2)
            self.patches = np.empty(self.windows.shape, dtype=np.float32)
            self.matrix = self.patches.reshape(h * w, -1)
        else:
            self.patches = np.empty((h, w, channels), dtype=np.float32)
            self.matrix = self.patches.reshape(h * w, channels)

    def __call__(self, x: np.ndarray, weights: dict[str, np.ndarray], name: str) -> np.ndarray:
        if self.pad:
            self.center[:] = x
            np.copyto(self.patches, self.windows)
        elif self.stride == 1:
            np.copyto(self.patches, x)
        else:
            np.copyto(self.patches, x[::self.stride, ::self.stride])
        _affine(self.matrix, weights, name, self.flat_out)
        return self.out


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0, out=x)


class _Inference:
    def __init__(self) -> None:
        self.rgb = np.empty((HEIGHT * WIDTH, 3), dtype=np.uint8)
        self.resized = self.rgb.reshape((HEIGHT, WIDTH, 3))
        self.image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
        self.stem = _Conv(self.image.shape, 64, 7, 2)
        h, w, channels = self.stem.out.shape
        self.pool_pad = np.full((h + 2, w + 2, channels), -np.inf, dtype=np.float32)
        self.pool_windows = sliding_window_view(self.pool_pad, (3, 3), axis=(0, 1))[::2, ::2]
        self.pool = np.empty(self.pool_windows.shape[:3], dtype=np.float32)
        shape = self.pool.shape
        self.blocks = []
        for name, _, outputs, stride in BLOCKS:
            conv1 = _Conv(shape, outputs, 3, stride)
            conv2 = _Conv(conv1.out.shape, outputs, 3)
            downsample = _Conv(shape, outputs, 1, stride) if stride != 1 else None
            self.blocks.append((name, conv1, conv2, downsample))
            shape = conv2.out.shape
        self.proj = _Conv(shape, PROJ_CHANNELS, 1, 1)
        self.features = np.empty(FEATURES, dtype=np.float32)
        self.hidden1 = np.empty(HIDDEN1, dtype=np.float32)
        self.hidden2 = np.empty(HIDDEN2, dtype=np.float32)
        self.action = np.empty(2, dtype=np.float32)

    def predict(self, frame: np.ndarray, speed_mps: float, weights: dict[str, np.ndarray]) -> np.ndarray:
        offsets = _resize_offsets(*frame.shape[:2])
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self.rgb, mode="clip")
        np.divide(self.resized, np.float32(255), out=self.image)
        self.image -= MEAN
        self.image /= STD
        self.pool_pad[1:-1, 1:-1] = _relu(self.stem(self.image, weights, STEM))
        self.pool_windows.max(axis=(-2, -1), out=self.pool)
        x = self.pool
        for name, conv1, conv2, downsample in self.blocks:
            skip = downsample(x, weights, f"{name}.downsample.0") if downsample is not None else x
            y = _relu(conv1(x, weights, f"{name}.conv1"))
            x = conv2(y, weights, f"{name}.conv2")
            x += skip
            _relu(x)
        projected = _relu(self.proj(x, weights, "proj"))
        self.features[:-2] = projected.ravel()
        s_norm = float(speed_mps) / SPEED_SCALE
        self.features[-2] = s_norm
        self.features[-1] = s_norm * s_norm
        _affine(self.features, weights, "head.0", self.hidden1)
        _affine(_relu(self.hidden1), weights, "head.2", self.hidden2)
        _affine(_relu(self.hidden2), weights, "head.4", self.action)
        return self.action


def _limit_blas_threads() -> None:
    mode = getattr(os, "RTLD_NOLOAD", None)
    if mode is None:
        return
    bundled_libs = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    for library in bundled_libs.glob("libscipy_openblas64_*.so"):
        try:
            set_threads = ctypes.CDLL(str(library), mode=mode).scipy_openblas_set_num_threads64_
        except (OSError, AttributeError):
            continue
        set_threads.argtypes = (ctypes.c_int,)
        set_threads.restype = None
        set_threads(1)
        return


class Driver:
    def __init__(self, controller: ControllerConfig = ControllerConfig()) -> None:
        self.controller_config = controller

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError(f"Stage {CHECKPOINT} in the weights directory")
        with np.load(weights_dir / CHECKPOINT, allow_pickle=False) as data:
            if data["format"].item() != FORMAT:
                raise ValueError(f"{CHECKPOINT}: unsupported checkpoint format")
            weights = {}
            for name, shape in weight_shapes().items():
                value = data[name].astype(np.float32, copy=False)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"{CHECKPOINT}: invalid {name}, expected shape {shape}")
                weights[name] = np.ascontiguousarray(value)
            self.speed_cap = float(data["speed_cap"].item())
            if not 0 < self.speed_cap <= SPEED_SCALE:
                raise ValueError(f"{CHECKPOINT}: invalid speed_cap")
        self.weights = weights
        self.controller = Controller(self.controller_config)
        _limit_blas_threads()
        self.inference = _Inference()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(3):
            self.inference.predict(frame, 0.0, self.weights)

    def drive(self, observation: Observation) -> Action:
        steer, speed = self.inference.predict(observation.frame, observation.speed_mps, self.weights)
        return self.controller.action(
            observation,
            float(np.clip(steer, -1.0, 1.0)) * STEER_SCALE,
            float(np.clip(speed * SPEED_SCALE, 0.5, self.speed_cap)),
            self.speed_cap,
        )
