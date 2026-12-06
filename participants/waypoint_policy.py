"""Compact PPO car steered and paced through camera-predicted arc-length waypoints and a speed profile.

A second compact NumPy CNN (same 32x48 encoder shape as the PPO actor) predicts the racing line as
ego-frame waypoints at fixed arc lengths ahead plus the reachable speed at each one. The PPO actor
still runs behind its 15 ms budget guard; the geometry sets the target speed and blends into steering.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import atan, sqrt
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simulation.grand_prix.policy import Action, Observation

from .compact_gate_policy import CHANNELS, HEIGHT, WIDTH, BudgetedCompactGateDriver, _resize_index

WAYPOINT_CHECKPOINT = "waypoint-heads.weights.npz"
WAYPOINT_CHECKPOINT_SHA256 = "fc859230a0bc540a6a8bd9c8e338c4e4e2cbd21aaa3d95309efb32cea3ff68f1"
WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4189
SPEED_CAP = 8.0


@dataclass(frozen=True)
class WaypointConfig:
    steer_weight: float = 0.0
    lookahead_s: float = 0.35
    lookahead_min_m: float = 1.2
    speed_weight: float = 1.0
    speed_scale: float = 1.0
    brake_mps2: float = 4.0
    reaction_s: float = 0.25
    min_speed: float = 2.0
    ceiling: bool = True
    boost_weight: float = 0.0
    decel_mps2: float = 4.0
    control_dt_s: float = 0.05


TUNED_WAYPOINT = WaypointConfig()


class _WaypointInference:
    def __init__(self, weights):
        self.weights = weights
        self.image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
        self.heads = sorted(int(k.split(".")[2]) for k in weights if k.startswith("wp.head.") and k.endswith("weight"))

    def predict(self, frame):
        w = self.weights
        np.divide(frame[_resize_index(*frame.shape[:2])], np.float32(255), out=self.image)
        x = self.image
        for i in range(len(CHANNELS)):
            padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
            windows = sliding_window_view(padded, (3, 3), axis=(0, 1))[::2, ::2]
            patches = windows.transpose(0, 1, 3, 4, 2).reshape(*windows.shape[:2], -1)
            x = patches @ w[f"wp.lite.{i}.weight"] + w[f"wp.lite.{i}.bias"]
            np.maximum(x, 0, out=x)
        x = x.ravel()
        for i in self.heads:
            x = x @ w[f"wp.head.{i}.weight"] + w[f"wp.head.{i}.bias"]
            if i != self.heads[-1]:
                np.maximum(x, 0, out=x)
        return x


def geometry_targets(output, distances, speed_mps, cfg):
    """Pure-pursuit steering and braking-limited target speed from one head output."""
    k = len(distances)
    forward = distances + output[:k]
    left = output[k:2 * k]
    profile = np.maximum(output[2 * k:], 0.0) * SPEED_CAP
    lookahead = max(cfg.lookahead_min_m, cfg.lookahead_s * speed_mps)
    f = float(np.interp(lookahead, distances, forward))
    lat = float(np.interp(lookahead, distances, left))
    steer = atan(2.0 * WHEELBASE_M * lat / max(f * f + lat * lat, 1e-3))
    reaction = cfg.reaction_s * speed_mps
    gaps = np.maximum(np.concatenate(((0.0,), distances)) - reaction, 0.0)
    speeds = np.concatenate((profile[-1:], profile[:k]))
    target = float(np.min(np.sqrt(speeds * speeds + 2.0 * cfg.brake_mps2 * gaps)))
    return steer, target


class WaypointDriver(BudgetedCompactGateDriver):
    def __init__(self, waypoint: WaypointConfig = TUNED_WAYPOINT, **kwargs) -> None:
        kwargs.setdefault("slope_mps_per_rad", 0.0 if waypoint.speed_weight >= 1.0 and not waypoint.ceiling else None)
        kwargs.setdefault("deadband_rad", None)
        super().__init__(**kwargs)
        self.waypoint = waypoint
        self._last_target = None

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Stage {WAYPOINT_CHECKPOINT} in the weights directory")
        payload = (weights_dir / WAYPOINT_CHECKPOINT).read_bytes()
        if WAYPOINT_CHECKPOINT_SHA256 and sha256(payload).hexdigest() != WAYPOINT_CHECKPOINT_SHA256:
            raise ValueError(f"{WAYPOINT_CHECKPOINT} does not match the pinned weights revision")
        with np.load(BytesIO(payload), allow_pickle=False) as checkpoint:
            self.distances = np.asarray(checkpoint["distances"], dtype=np.float32)
            weights = {k: np.ascontiguousarray(checkpoint[k], dtype=np.float32)
                       for k in checkpoint.files if k.startswith("wp.")}
        self._geometry = _WaypointInference(weights)
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        for _ in range(3):
            self._geometry.predict(frame)
        super().load(weights_dir)
        self._last_target = None

    def drive(self, observation: Observation) -> Action:
        action = super().drive(observation)
        if self._last_target is not None and self._last_target[0] == observation.tick:
            self._last_target = (observation.tick, action.target_speed_mps)
        return action

    def _drive(self, observation: Observation) -> Action:
        action = super()._drive(observation)
        cfg = self.waypoint
        output = self._geometry.predict(observation.frame)
        steer, target = geometry_targets(output, self.distances, observation.speed_mps, cfg)
        steering = action.steering_rad + cfg.steer_weight * (steer - action.steering_rad)
        steering = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, steering))
        target = max(cfg.min_speed, min(SPEED_CAP, cfg.speed_scale * target))
        if observation.car_state is not None:
            target *= 1.0 - self._vision_controller.strike_derate * min(2, observation.car_state.track_limit_strikes)
        if cfg.ceiling:
            speed = min(action.target_speed_mps, target) + cfg.boost_weight * max(0.0, target - action.target_speed_mps)
        else:
            speed = action.target_speed_mps + cfg.speed_weight * (target - action.target_speed_mps)
        if cfg.decel_mps2 and self._last_target is not None and self._last_target[0] == observation.tick - 1:
            speed = max(speed, self._last_target[1] - cfg.decel_mps2 * cfg.control_dt_s)
        self._last_target = (observation.tick, speed)
        return replace(action, steering_rad=steering, target_speed_mps=max(0.5, min(SPEED_CAP, speed)))


Drive = WaypointDriver
