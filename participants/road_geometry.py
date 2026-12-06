"""Frozen-feature road geometry and camera-only pure pursuit."""

import math

import numpy as np

CHECKPOINT = "road-geometry.weights.npz"
FORMAT = "road-geometry-v1"
CURVATURE_SEGMENTS = 6
SEGMENT_M = 1.0
FREE_DISTANCE_M = 12.0
WHEELBASE_M = 0.33
OUTPUTS = 3 + CURVATURE_SEGMENTS
LOWER = np.array([-1.5, -0.65, *([-0.9] * CURVATURE_SEGMENTS), 0.0], dtype=np.float32)
UPPER = np.array([1.5, 0.65, *([0.9] * CURVATURE_SEGMENTS), FREE_DISTANCE_M], dtype=np.float32)


class GeometryHead:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias
        self.output = np.empty(OUTPUTS, dtype=np.float32)

    @classmethod
    def load(cls, directory, features):
        with np.load(directory / CHECKPOINT, allow_pickle=False) as checkpoint:
            if checkpoint["format"].item() != FORMAT:
                raise ValueError(f"{CHECKPOINT}: unsupported checkpoint format")
            weight = np.ascontiguousarray(checkpoint["weight"], dtype=np.float32)
            bias = np.ascontiguousarray(checkpoint["bias"], dtype=np.float32)
        if (weight.shape != (features, OUTPUTS) or bias.shape != (OUTPUTS,)
                or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
            raise ValueError(f"{CHECKPOINT}: invalid geometry head weights")
        return cls(weight, bias)

    def __call__(self, features):
        np.matmul(features, self.weight, out=self.output)
        self.output += self.bias
        return np.clip(self.output, LOWER, UPPER, out=self.output).tolist()


def pursuit_steering(offset, heading, curvature, speed):
    """Offset is positive left of centre; heading and curvature are positive left."""
    distance = min(CURVATURE_SEGMENTS * SEGMENT_M, 0.8 + 0.33 * max(0.0, speed))
    x, y = offset * math.sin(heading), -offset * math.cos(heading)
    for bend in curvature:
        step = min(distance, SEGMENT_M)
        half_turn = 0.5 * bend * step
        chord = step * math.sin(half_turn) / half_turn if half_turn else step
        x += chord * math.cos(heading + half_turn)
        y += chord * math.sin(heading + half_turn)
        heading += 2.0 * half_turn
        distance -= step
        if distance <= 0:
            break
    return math.atan2(2.0 * WHEELBASE_M * y, max(1e-6, x * x + y * y))


def preview_speed(curvature, free_distance, speed, braking, lateral_accel):
    reaction = 0.5 + 0.2 * speed
    limit_sq = 3.8**2 + 2.0 * braking * max(0.0, free_distance - reaction)
    for i, bend in enumerate(curvature):
        available = max(0.0, (i + 0.5) * SEGMENT_M - reaction)
        limit_sq = min(limit_sq, lateral_accel / max(1e-4, abs(bend)) + 2.0 * braking * available)
    return math.sqrt(limit_sq)
