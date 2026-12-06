"""Offline NumPy inference for a truncated ImageNet ResNet-18 (layer3) driving policy."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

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
        _limit_blas_threads()
        self.inference = _Inference()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(3):
            self.inference.predict(frame, 0.0, self.weights)

    def drive(self, observation: Observation) -> Action:
        steer, speed = self.inference.predict(observation.frame, observation.speed_mps, self.weights)
        return Action(
            float(np.clip(steer, -1.0, 1.0)) * STEER_SCALE,
            float(np.clip(speed * SPEED_SCALE, 0.5, self.speed_cap)),
        )
