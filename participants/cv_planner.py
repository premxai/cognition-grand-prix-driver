"""Camera geometry and speed planning for the official solo time trial."""

from contextvars import ContextVar
from functools import cached_property, lru_cache
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation


STOCK_CAMERA_SHAPE = (120, 160)
_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1
_MAX_SPEED = 6.8
_LATERAL_ACCEL = 4.2
_BRAKING = 3.4
_REACTION_S = 0.25


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


def _road_mask(samples: np.ndarray, profile=None) -> np.ndarray:
    samples = samples.astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    rg, bg = red - green, blue - green
    road = (green >= 14) & (green <= 245)
    stock = (np.abs(rg) <= 23) & (np.abs(bg) <= 26)
    if profile is None:
        return road & stock
    rg_low, rg_high, bg_low, bg_high = profile
    adapted = (rg >= rg_low) & (rg <= rg_high) & (bg >= bg_low) & (bg <= bg_high)
    return road & (stock | adapted)


class RoadPreview:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame

    @cached_property
    def ground_pixels(self):
        calibration = (102.7, 7.88, 0.216) if self.frame.shape[:2] == (240, 320) else ()
        return _ground_pixels(*self.frame.shape[:2], *calibration)

    @cached_property
    def profile(self):
        h, w = self.frame.shape[:2]
        if h < 40 or w < 40:
            return None
        patch = self.frame[3 * h // 4:7 * h // 8:4, 15 * w // 32:17 * w // 32:4].astype(np.int16)
        green = patch[..., 1]
        chroma = patch[..., (0, 2)] - green[..., None]
        mean = chroma.mean(axis=(0, 1))
        spread = chroma.std(axis=(0, 1))
        if (np.all(np.abs(mean) + 2 * spread <= (23, 26))
                or np.any(np.abs(mean) > 45) or np.any(spread > 12)
                or not 20 <= green.mean() <= 170 or green.std() > 24):
            return None
        spread = np.clip(3 * spread, 14, 26)
        return (math.ceil(mean[0] - spread[0]), math.floor(mean[0] + spread[0]),
                math.ceil(mean[1] - spread[1]), math.floor(mean[1] + spread[1]))

    @cached_property
    def centerline(self):
        return _centerline(self.frame, preview=self)

    @property
    def confidence(self) -> float:
        x, _ = self.centerline
        return min(1.0, float(x[-1] - x[0]) / 6.0) if len(x) else 0.0

    def curvature_ceiling(self, speed: float, *, a_lat: float, decel: float,
                          conf_thresh: float, pd_gain: float, speed_cap: float) -> float:
        if self.confidence < conf_thresh:
            return speed_cap
        x, y = (a[::4] for a in self.centerline)
        if len(x) < 3:
            return speed_cap
        dx, dy = np.diff(x), np.diff(y)
        ds = np.hypot(dx, dy)
        heading = np.arctan2(dy, dx)
        curvature = np.abs(np.diff(heading)) / (0.5 * (ds[:-1] + ds[1:]))
        limits_sq = np.minimum(speed_cap ** 2, a_lat / np.maximum(curvature, 1e-4))
        station = np.cumsum(ds)[:-1] + x[0]
        distance = np.maximum(0.0, station - (0.5 + 0.2 * speed))
        # Unroll the backward braking recurrence in squared speed at the car.
        ceiling = math.sqrt(float(np.min(limits_sq + 2.0 * decel * distance)))
        return max(0.0, min(speed_cap, ceiling - pd_gain * max(0.0, speed - ceiling)))


_tick_preview: ContextVar[RoadPreview | None] = ContextVar("_tick_preview", default=None)


def _centerline(frame: np.ndarray, calibration=(), *, preview=None) -> tuple[np.ndarray, np.ndarray]:
    if preview is None:
        rows, cols, visible = _ground_pixels(*frame.shape[:2], *calibration)
    else:
        rows, cols, visible = preview.ground_pixels
    samples = frame[rows[:, None], cols]
    road = visible & _road_mask(samples, None if preview is None else preview.profile)

    transitions = np.empty((road.shape[0], road.shape[1] + 1), dtype=bool)
    transitions[:, 0] = road[:, 0]
    transitions[:, -1] = road[:, -1]
    np.not_equal(road[:, 1:], road[:, :-1], out=transitions[:, 1:-1])
    strip_ids, edges = transitions.nonzero()
    if not len(edges):
        return _DISTANCES[:0], np.asarray([])
    starts, stops = edges[::2], edges[1::2]
    run_strips = strip_ids[::2]
    joins = (run_strips[1:] == run_strips[:-1]) & (starts[1:] - stops[:-1] <= 5)
    start_mask = np.concatenate(([True], ~joins))
    stop_mask = np.concatenate((~joins, [True]))
    lows = _LATERAL[starts[start_mask]]
    highs = _LATERAL[stops[stop_mask] - 1]
    broad = highs - lows >= 0.35
    lows, highs = lows[broad], highs[broad]
    offsets = np.bincount(run_strips[start_mask][broad], minlength=len(road)).cumsum()
    first_visible = _LATERAL[visible.argmax(axis=1)]
    last_visible = _LATERAL[len(_LATERAL) - 1 - visible[:, ::-1].argmax(axis=1)]

    centers = []
    previous = 0.0
    start = 0
    lows, highs = lows.tolist(), highs.tolist()
    for strip, stop in enumerate(offsets.tolist()):
        if stop == start:
            break
        index = start
        gap = max(lows[index] - previous, previous - highs[index])
        if stop > start + 1:
            best = gap + 0.15 * abs((lows[index] + highs[index]) / 2 - previous)
            for other in range(start + 1, stop):
                other_gap = max(lows[other] - previous, previous - highs[other])
                score = other_gap + 0.15 * abs((lows[other] + highs[other]) / 2 - previous)
                if score < best:
                    index, gap, best = other, other_gap, score
        start = stop
        if gap > 0.4:
            break
        low, high = lows[index], highs[index]
        first, last = first_visible[strip], last_visible[strip]
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = (min(max(previous, minimum_center), maximum_center)
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        else:
            center = (low + high) / 2
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    return _DISTANCES[:len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(_LATERAL_ACCEL / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, 1.6 if x[-1] < _DISTANCES[-1] else _MAX_SPEED]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * _REACTION_S - 0.6)
    return float(min(_MAX_SPEED, np.min(np.sqrt(limits**2 + 2 * _BRAKING * available))))


class Driver:
    camera_calibration = ()

    def drive(self, observation: Observation) -> Action:
        preview = _tick_preview.get()
        if preview is not None and preview.frame is observation.frame and not self.camera_calibration:
            x, y = preview.centerline
        else:
            x, y = _centerline(observation.frame, self.camera_calibration)
        if not len(x):
            return Action(0.0, 0.0)
        lookahead = np.clip(0.90 + 0.16 * observation.speed_mps, 1.0, 1.75)
        forward = min(lookahead, x[-1])
        lateral = float(np.interp(forward, x, y))
        curvature = 2 * lateral / (forward**2 + lateral**2)
        steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
        local_limit = math.sqrt(_LATERAL_ACCEL / max(abs(curvature), 1e-4))
        speed = min(local_limit, _target_speed(x, y, observation.speed_mps))
        return Action(steer, speed)


drive = Driver().drive
