"""Low-latency pure-NumPy bird's-eye view (BEV) driving policy with road/kerb/grass masks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .vision_resnet_policy import (
    Controller,
    ControllerConfig,
    SPEED_SCALE,
    STEER_SCALE,
    _Conv,
    _affine,
    _limit_blas_threads,
    _relu,
)

# Metric BEV grid in car coordinates: forward [0.6..15.0m] (power-spaced for crisp near-field),
# lateral [+5.5..-5.5m] (left to right, matching image column order).
BEV_H, BEV_W = 40, 48
BEV_FWD_MIN, BEV_FWD_MAX, BEV_FWD_POWER = 0.6, 15.0, 1.6
BEV_LAT_MAX = 5.5

# Official Godot onboard camera intrinsics fitted on Spielberg/Silverstone/Spa.
CAM_HEIGHT_M = 0.216
CAM_PITCH_DEG = 7.88
CAM_HFOV_DEG = 102.7

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Compact 4-stage BEV CNN: 40x48 -> 20x24 -> 10x12 -> 5x6 -> proj(32) -> MLP(962->128->32->2)
CONV_CHANNELS = (32, 64, 96, 96)
SEG_HIDDEN = 16
SEG_CLASSES = 3  # 0=grass/off-track, 1=road/tarmac, 2=kerb/edge-line
PROJ_CHANNELS = 32
SPATIAL_H, SPATIAL_W = BEV_H // 8, BEV_W // 8  # 5, 6
FEATURES = SPATIAL_H * SPATIAL_W * PROJ_CHANNELS + 2
HIDDEN1, HIDDEN2 = 128, 32

CHECKPOINT = "bev-driver.weights.npz"
FORMAT = "bev-cnn-v1"
MODES = ("rgb", "mask_input", "learned_mask", "pure_mask")

# Default BEV controller: no _preview_speed (saves ~0.6 ms/step on CPU).
BEV_CONTROLLER = ControllerConfig(
    low_speed_gain=1.0,
    high_speed_gain=1.12,
    steering_smoothing=0.0,
    speed_scale=1.28,
    rise_smoothing=0.05,
    strike_derate=0.02,
    preview_weight=0.0,
)


@lru_cache(maxsize=1)
def bev_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return (F, L) metric grids of shape (BEV_H, BEV_W) in metres."""
    t = np.linspace(0.0, 1.0, BEV_H, dtype=np.float32)
    fwd = BEV_FWD_MIN + (BEV_FWD_MAX - BEV_FWD_MIN) * (t ** BEV_FWD_POWER)
    lat = np.linspace(BEV_LAT_MAX, -BEV_LAT_MAX, BEV_W, dtype=np.float32)
    return np.meshgrid(fwd, lat, indexing="ij")


@lru_cache(maxsize=8)
def bev_projection(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (flat_offsets, valid_mask) mapping a (height, width, 3) frame into (BEV_H, BEV_W)."""
    F, L = bev_grid()
    focal = width / (2.0 * math.tan(math.radians(CAM_HFOV_DEG / 2.0)))
    pitch = math.radians(CAM_PITCH_DEG)
    depth = F * math.cos(pitch) + CAM_HEIGHT_M * math.sin(pitch)
    rows = height / 2.0 + focal * (CAM_HEIGHT_M * math.cos(pitch) - F * math.sin(pitch)) / depth
    cols = width / 2.0 - focal * L / depth
    valid = (cols >= 0.0) & (cols < width) & (rows >= 0.0) & (rows < height)
    r_idx = np.clip(rows.astype(np.int32), 0, height - 1)
    c_idx = np.clip(cols.astype(np.int32), 0, width - 1)
    offsets = (r_idx * width + c_idx).ravel()
    return offsets, valid.astype(np.float32)


def project_to_bev(frames: np.ndarray) -> np.ndarray:
    """Warp a single frame (H, W, 3) or batch (N, H, W, 3) to uint8 BEV (..., BEV_H, BEV_W, 3)."""
    h, w = frames.shape[-3:-1]
    offsets, valid = bev_projection(h, w)
    valid_u8 = (valid > 0.5).astype(np.uint8)[..., None]
    if frames.ndim == 3:
        out = frames.reshape(-1, 3)[offsets].reshape(BEV_H, BEV_W, 3)
        return out * valid_u8
    flat = frames.reshape(frames.shape[0], -1, 3)
    out = np.take(flat, offsets, axis=1).reshape(frames.shape[0], BEV_H, BEV_W, 3)
    return out * valid_u8[None]


def heuristic_bev_mask(rgb_01: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fast vectorized 3-channel (grass, road, kerb) soft mask from [0, 1] BEV RGB.

    Uses chromaticity (saturation), luminance, and local contrast so it works across
    stock practice sim, replica, and Godot palettes in ~0.08 ms.
    """
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, np.float32(1e-4))
    lum = (r + g + b) * np.float32(1.0 / 3.0)
    # Neutral dark-to-mid surface = road; bright low-sat = white edge line / kerb; chromatic = grass/sand.
    road = np.clip((np.float32(0.24) - sat) * np.float32(8.0), 0.0, 1.0) * np.clip(
        (np.float32(0.62) - lum) * np.float32(8.0), 0.0, 1.0
    ) * np.clip((lum - np.float32(0.10)) * np.float32(10.0), 0.0, 1.0)
    kerb = np.clip((lum - np.float32(0.56)) * np.float32(8.0), 0.0, 1.0) * np.clip(
        (np.float32(0.32) - sat) * np.float32(6.0), 0.0, 1.0
    )
    grass = np.clip(np.float32(1.0) - np.maximum(road, kerb), 0.0, 1.0)
    mask = np.stack((grass, road, kerb), axis=-1).astype(np.float32)
    mask *= valid[..., None]
    return mask


def input_channels_for_mode(mode: str) -> int:
    if mode not in MODES:
        raise ValueError(f"Unknown BEV mode: {mode}")
    return 6 if mode in ("mask_input", "learned_mask") else 3


def weight_shapes(mode: str) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}

    def layer(name: str, inputs: int, outputs: int) -> None:
        shapes[f"{name}.weight"] = (inputs, outputs)
        shapes[f"{name}.bias"] = (outputs,)

    if mode in ("learned_mask", "pure_mask"):
        layer("seg1", 9 * 3, SEG_HIDDEN)
        layer("seg2", 9 * SEG_HIDDEN, SEG_CLASSES)

    c_in = input_channels_for_mode(mode)
    c1, c2, c3, c4 = CONV_CHANNELS
    layer("conv1", 9 * c_in, c1)
    layer("conv2", 9 * c1, c2)
    layer("conv3", 9 * c2, c3)
    layer("conv4", 9 * c3, c4)
    layer("proj", c4, PROJ_CHANNELS)
    layer("head.0", FEATURES, HIDDEN1)
    layer("head.2", HIDDEN1, HIDDEN2)
    layer("head.4", HIDDEN2, 2)
    return shapes


def _softmax_last(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    np.subtract(x, m, out=out)
    np.exp(out, out=out)
    out /= out.sum(axis=-1, keepdims=True)
    return out


class _Inference:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        c_in = input_channels_for_mode(mode)
        self.rgb_flat = np.empty((BEV_H * BEV_W, 3), dtype=np.uint8)
        self.rgb_view = self.rgb_flat.reshape((BEV_H, BEV_W, 3))
        self.rgb_01 = np.empty((BEV_H, BEV_W, 3), dtype=np.float32)
        self.rgb_norm = np.empty((BEV_H, BEV_W, 3), dtype=np.float32)
        self.policy_in = np.empty((BEV_H, BEV_W, c_in), dtype=np.float32)

        if mode in ("learned_mask", "pure_mask"):
            self.seg1 = _Conv((BEV_H, BEV_W, 3), SEG_HIDDEN, 3, 1)
            self.seg2 = _Conv((BEV_H, BEV_W, SEG_HIDDEN), SEG_CLASSES, 3, 1)
            self.seg_probs = np.empty((BEV_H, BEV_W, SEG_CLASSES), dtype=np.float32)
        else:
            self.seg1 = self.seg2 = self.seg_probs = None

        c1, c2, c3, c4 = CONV_CHANNELS
        self.conv1 = _Conv((BEV_H, BEV_W, c_in), c1, 3, 2)
        self.conv2 = _Conv(self.conv1.out.shape, c2, 3, 2)
        self.conv3 = _Conv(self.conv2.out.shape, c3, 3, 2)
        self.conv4 = _Conv(self.conv3.out.shape, c4, 3, 1)
        self.proj = _Conv(self.conv4.out.shape, PROJ_CHANNELS, 1, 1)
        self.features = np.empty(FEATURES, dtype=np.float32)
        self.hidden1 = np.empty(HIDDEN1, dtype=np.float32)
        self.hidden2 = np.empty(HIDDEN2, dtype=np.float32)
        self.action = np.empty(2, dtype=np.float32)

    def predict(self, frame: np.ndarray, speed_mps: float, weights: dict[str, np.ndarray]) -> np.ndarray:
        offsets, valid = bev_projection(*frame.shape[:2])
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self.rgb_flat, mode="clip")
        np.divide(self.rgb_view, np.float32(255.0), out=self.rgb_01)
        np.subtract(self.rgb_01, MEAN, out=self.rgb_norm)
        np.divide(self.rgb_norm, STD, out=self.rgb_norm)
        self.rgb_norm *= valid[..., None]

        if self.mode == "rgb":
            np.copyto(self.policy_in, self.rgb_norm)
        elif self.mode == "mask_input":
            self.policy_in[..., :3] = self.rgb_norm
            self.policy_in[..., 3:] = heuristic_bev_mask(self.rgb_01, valid)
        elif self.mode == "learned_mask":
            s1 = _relu(self.seg1(self.rgb_norm, weights, "seg1"))
            logits = self.seg2(s1, weights, "seg2")
            probs = _softmax_last(logits, self.seg_probs)
            probs *= valid[..., None]
            self.policy_in[..., :3] = self.rgb_norm
            self.policy_in[..., 3:] = probs
        else:  # pure_mask
            s1 = _relu(self.seg1(self.rgb_norm, weights, "seg1"))
            logits = self.seg2(s1, weights, "seg2")
            probs = _softmax_last(logits, self.seg_probs)
            probs *= valid[..., None]
            np.copyto(self.policy_in, probs)

        x = _relu(self.conv1(self.policy_in, weights, "conv1"))
        x = _relu(self.conv2(x, weights, "conv2"))
        skip = _relu(self.conv3(x, weights, "conv3"))
        y = self.conv4(skip, weights, "conv4")
        y += skip
        _relu(y)
        projected = _relu(self.proj(y, weights, "proj"))
        self.features[:-2] = projected.ravel()
        s_norm = float(speed_mps) / SPEED_SCALE
        self.features[-2] = s_norm
        self.features[-1] = s_norm * s_norm
        _affine(self.features, weights, "head.0", self.hidden1)
        _affine(_relu(self.hidden1), weights, "head.2", self.hidden2)
        _affine(_relu(self.hidden2), weights, "head.4", self.action)
        return self.action


class Driver:
    def __init__(self, controller: ControllerConfig = BEV_CONTROLLER) -> None:
        self.controller_config = controller

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError(f"Stage {CHECKPOINT} in the weights directory")
        with np.load(weights_dir / CHECKPOINT, allow_pickle=False) as data:
            if data["format"].item() != FORMAT:
                raise ValueError(f"{CHECKPOINT}: unsupported checkpoint format")
            mode = str(data["mode"].item())
            if mode not in MODES:
                raise ValueError(f"{CHECKPOINT}: unsupported mode {mode}")
            weights = {}
            for name, shape in weight_shapes(mode).items():
                value = data[name].astype(np.float32, copy=False)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"{CHECKPOINT}: invalid {name}, expected shape {shape}")
                weights[name] = np.ascontiguousarray(value)
            self.speed_cap = float(data["speed_cap"].item())
            if not 0 < self.speed_cap <= SPEED_SCALE:
                raise ValueError(f"{CHECKPOINT}: invalid speed_cap")
        self.mode = mode
        self.weights = weights
        self.controller = Controller(self.controller_config)
        _limit_blas_threads()
        self.inference = _Inference(mode)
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
