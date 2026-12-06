"""Ultra-fast pure-NumPy inference for a teacher-distilled compact ResNet driving student."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .vision_resnet_policy import (
    MEAN,
    SPEED_SCALE,
    STD,
    STEER_SCALE,
    Controller,
    ControllerConfig,
    TUNED_CONTROLLER,
    _Conv,
    _affine,
    _limit_blas_threads,
    _relu,
)

CHECKPOINT = "fast-student.weights.npz"
FORMAT = "fast-student-resnet-v1"

# Same tuned controller as GP2, but with preview_weight=0.0 to save ~0.6 ms/step
# of CPU edge-detection overhead while keeping full neural speed control.
FAST_STUDENT_CONTROLLER = ControllerConfig(
    low_speed_gain=TUNED_CONTROLLER.low_speed_gain,
    high_speed_gain=TUNED_CONTROLLER.high_speed_gain,
    steering_smoothing=TUNED_CONTROLLER.steering_smoothing,
    speed_scale=TUNED_CONTROLLER.speed_scale,
    rise_smoothing=TUNED_CONTROLLER.rise_smoothing,
    strike_derate=TUNED_CONTROLLER.strike_derate,
    preview_weight=0.0,
    brake_mps2=TUNED_CONTROLLER.brake_mps2,
    lateral_mps2=TUNED_CONTROLLER.lateral_mps2,
    side_ray_weight=TUNED_CONTROLLER.side_ray_weight,
)

_QUALIFYING_SPEED_MULTIPLIER = 1.50 / TUNED_CONTROLLER.speed_scale
_HIGH_SPEED_STEERING_GAIN = 1.065
_LATERAL_ACCEL_TIMES_WHEELBASE = 6.0
_BOOST_RISE_PER_TICK_MPS = 5.0 / 20.0
_BRAKING_MARGIN_MPS = 0.30


class _QualifyingPreset:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.previous_key: tuple[str, int] | None = None
        self.previous_boost = 0.0
        self.previous_steering = 0.0

    def apply(self, observation: Observation, action: Action, speed_cap: float) -> Action:
        phase, tick = observation.phase, observation.tick
        speed, steering = action.target_speed_mps, action.steering_rad
        if self.previous_key != (phase, tick - 1):
            self.previous_boost = 0.0
            self.previous_steering = steering
        steering_change = steering - self.previous_steering
        self.previous_key = (phase, tick)
        self.previous_steering = steering

        speed_fraction = min(1.0, max(0.0, observation.speed_mps / SPEED_SCALE))
        steering *= 1.0 + speed_fraction * (_HIGH_SPEED_STEERING_GAIN - 1.0)
        steering = min(STEER_SCALE, max(-STEER_SCALE, steering))
        anticipated = steering + 0.5 * steering_change
        curvature = math.tan(min(0.45, max(abs(steering), abs(anticipated))))
        ceiling = min(speed_cap, math.sqrt(_LATERAL_ACCEL_TIMES_WHEELBASE / max(curvature, 0.001)))

        braking_weight = min(1.0, max(0.0, 1.0 + (speed - observation.speed_mps) / _BRAKING_MARGIN_MPS))
        requested = (_QUALIFYING_SPEED_MULTIPLIER - 1.0) * speed * min(1.0, speed) * braking_weight
        boost = min(requested, max(0.0, ceiling - speed), self.previous_boost + _BOOST_RISE_PER_TICK_MPS)
        self.previous_boost = boost
        return replace(action, steering_rad=steering, target_speed_mps=speed + boost)


@dataclass(frozen=True)
class StudentArch:
    height: int
    width: int
    stem_k: int
    stem_c: int
    use_pool: bool
    blocks: tuple[tuple[str, int, int, int], ...]  # (name, in_c, out_c, stride)
    proj_c: int
    hidden1: int
    hidden2: int

    def to_json(self) -> str:
        return json.dumps({
            "height": self.height,
            "width": self.width,
            "stem_k": self.stem_k,
            "stem_c": self.stem_c,
            "use_pool": self.use_pool,
            "blocks": [list(b) for b in self.blocks],
            "proj_c": self.proj_c,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
        })

    @classmethod
    def from_json(cls, text: str) -> StudentArch:
        d = json.loads(text)
        return cls(
            height=int(d["height"]),
            width=int(d["width"]),
            stem_k=int(d["stem_k"]),
            stem_c=int(d["stem_c"]),
            use_pool=bool(d["use_pool"]),
            blocks=tuple((str(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in d["blocks"]),
            proj_c=int(d["proj_c"]),
            hidden1=int(d["hidden1"]),
            hidden2=int(d["hidden2"]),
        )


ARCH_PRESETS: dict[str, StudentArch] = {
    # ~0.48 ms local CPU, 193K params (~0.77 MB), 8.3M MACs (23x faster than GP2 ResNet-18)
    "tiny-48x72": StudentArch(
        height=48,
        width=72,
        stem_k=5,
        stem_c=24,
        use_pool=False,
        blocks=(
            ("layer1.0", 24, 32, 2),
            ("layer2.0", 32, 48, 2),
            ("layer3.0", 48, 64, 2),
        ),
        proj_c=32,
        hidden1=128,
        hidden2=48,
    ),
    # ~1.08 ms local CPU, 328K params (~1.31 MB), 16.6M MACs (10x faster than GP2 ResNet-18)
    "small-64x96": StudentArch(
        height=64,
        width=96,
        stem_k=3,
        stem_c=24,
        use_pool=True,
        blocks=(
            ("layer1.0", 24, 32, 1),
            ("layer2.0", 32, 64, 2),
            ("layer3.0", 64, 96, 2),
        ),
        proj_c=32,
        hidden1=128,
        hidden2=48,
    ),
    # ~1.28 ms local CPU, 549K params (~2.19 MB), 22.2M MACs (8.7x faster than GP2 ResNet-18)
    "resnet10-64x96": StudentArch(
        height=64,
        width=96,
        stem_k=5,
        stem_c=32,
        use_pool=True,
        blocks=(
            ("layer1.0", 32, 32, 1),
            ("layer2.0", 32, 64, 2),
            ("layer3.0", 64, 128, 2),
        ),
        proj_c=48,
        hidden1=192,
        hidden2=64,
    ),
}


@lru_cache(maxsize=16)
def _resize_indices_hw(src_h: int, src_w: int, dst_h: int, dst_w: int) -> tuple[np.ndarray, np.ndarray]:
    rows = ((2 * np.arange(dst_h) + 1) * src_h) // (2 * dst_h)
    cols = ((2 * np.arange(dst_w) + 1) * src_w) // (2 * dst_w)
    return rows[:, None], cols


def resize_frames_hw(frames: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    rows, cols = _resize_indices_hw(frames.shape[-3], frames.shape[-2], dst_h, dst_w)
    return frames[..., rows, cols, :]


@lru_cache(maxsize=16)
def _resize_offsets_hw(src_h: int, src_w: int, dst_h: int, dst_w: int) -> np.ndarray:
    rows, cols = _resize_indices_hw(src_h, src_w, dst_h, dst_w)
    return (rows * src_w + cols).ravel()


class _StudentInference:
    def __init__(self, arch: StudentArch) -> None:
        self.arch = arch
        self.rgb = np.empty((arch.height * arch.width, 3), dtype=np.uint8)
        self.resized = self.rgb.reshape((arch.height, arch.width, 3))
        self.image = np.empty((arch.height, arch.width, 3), dtype=np.float32)
        self.stem = _Conv(self.image.shape, arch.stem_c, arch.stem_k, 2)
        shape = self.stem.out.shape
        if arch.use_pool:
            h, w, c = shape
            self.pool_pad = np.full((h + 2, w + 2, c), -np.inf, dtype=np.float32)
            self.pool_windows = sliding_window_view(self.pool_pad, (3, 3), axis=(0, 1))[::2, ::2]
            self.pool = np.empty(self.pool_windows.shape[:3], dtype=np.float32)
            shape = self.pool.shape
        else:
            self.pool_pad = None
            self.pool_windows = None
            self.pool = None
        self.blocks = []
        for name, in_c, out_c, stride in arch.blocks:
            conv1 = _Conv(shape, out_c, 3, stride)
            conv2 = _Conv(conv1.out.shape, out_c, 3, 1)
            downsample = _Conv(shape, out_c, 1, stride) if (stride != 1 or in_c != out_c) else None
            self.blocks.append((name, conv1, conv2, downsample))
            shape = conv2.out.shape
        self.proj = _Conv(shape, arch.proj_c, 1, 1)
        feat_dim = self.proj.out.shape[0] * self.proj.out.shape[1] * arch.proj_c + 2
        self.features = np.empty(feat_dim, dtype=np.float32)
        self.hidden1 = np.empty(arch.hidden1, dtype=np.float32)
        self.hidden2 = np.empty(arch.hidden2, dtype=np.float32)
        self.action = np.empty(2, dtype=np.float32)

    def predict(self, frame: np.ndarray, speed_mps: float, weights: dict[str, np.ndarray]) -> np.ndarray:
        offsets = _resize_offsets_hw(frame.shape[0], frame.shape[1], self.arch.height, self.arch.width)
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self.rgb, mode="clip")
        np.divide(self.resized, np.float32(255), out=self.image)
        np.subtract(self.image, MEAN, out=self.image)
        np.divide(self.image, STD, out=self.image)
        x = _relu(self.stem(self.image, weights, "conv1"))
        if self.pool is not None:
            self.pool_pad[1:-1, 1:-1] = x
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


def load_weights(path: Path) -> tuple[StudentArch, dict[str, np.ndarray], float, ControllerConfig | None]:
    with np.load(path, allow_pickle=False) as data:
        if "format" not in data or str(data["format"]) != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} checkpoint")
        arch = StudentArch.from_json(str(data["arch_json"]))
        speed_cap = float(data["speed_cap"]) if "speed_cap" in data else SPEED_SCALE
        ctrl_cfg = None
        if "controller_json" in data:
            raw_ctrl = str(data["controller_json"])
            if raw_ctrl:
                ctrl_cfg = ControllerConfig(**json.loads(raw_ctrl))
        meta_keys = {"format", "arch_json", "speed_cap", "controller_json"}
        weights = {
            k: np.ascontiguousarray(data[k].astype(np.float32))
            for k in data.files
            if k not in meta_keys
        }
    return arch, weights, speed_cap, ctrl_cfg


class Driver:
    def __init__(self, controller: ControllerConfig = FAST_STUDENT_CONTROLLER) -> None:
        self.arch: StudentArch | None = None
        self.weights: dict[str, np.ndarray] | None = None
        self.speed_cap = SPEED_SCALE
        self.inference: _StudentInference | None = None
        self._default_controller = controller
        self.controller = Controller(controller)
        self._qualifying_preset = _QualifyingPreset()

    def reset(self) -> None:
        self.controller.reset()
        self._qualifying_preset.reset()

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a directory containing {CHECKPOINT}")
        path = weights_dir / CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        self.arch, self.weights, self.speed_cap, saved_ctrl = load_weights(path)
        _limit_blas_threads()
        self.inference = _StudentInference(self.arch)
        self.controller = Controller(saved_ctrl if saved_ctrl is not None else self._default_controller)
        self._qualifying_preset = _QualifyingPreset()

    def drive(self, observation: Observation) -> Action:
        if self.weights is None or self.inference is None:
            raise RuntimeError("Call load() before drive()")
        raw = self.inference.predict(observation.frame, observation.speed_mps, self.weights)
        steering = float(raw[0]) * STEER_SCALE
        speed = float(raw[1]) * SPEED_SCALE
        action = self.controller.action(observation, steering, speed, self.speed_cap)
        if observation.phase != "race":
            return self._qualifying_preset.apply(observation, action, self.speed_cap)
        return action
