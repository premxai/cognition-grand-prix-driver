"""Race-only speed matching and visually checked passing."""

from dataclasses import replace
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation, OpponentReading

from .cv_planner import _centerline, _ground_pixels, _LATERAL


_CAR_LENGTH_M = 0.58
_CAR_WIDTH_M = 0.31
_WHEELBASE_M = 0.33
_PASS_OFFSET_M = 0.58
_CREEP_PASS_OFFSET_M = 0.65
_CREEP_SPEED_MPS = 0.6
_PASS_RANGE_M = 4.8
_REJOIN_GAP_M = 1.3


def _lane_offset(car: OpponentReading) -> float:
    half_heading = max(-0.6, min(0.6, car.relative_heading_rad / 2))
    return car.lateral_m - car.longitudinal_m * math.tan(half_heading)


def _clearance(car: OpponentReading) -> float:
    return (_CAR_WIDTH_M + car.width_m) / 2 + 0.10


def _footprint_clearance(car: OpponentReading) -> float:
    heading = car.relative_heading_rad
    projected_width = abs(math.cos(heading)) * car.width_m + abs(math.sin(heading)) * car.length_m
    return (_CAR_WIDTH_M + projected_width) / 2 + 0.10


def _blocks_lane(car: OpponentReading, offset: float, ego_speed: float) -> bool:
    if car.longitudinal_m <= 0 or car.track_gap_m <= 0:
        return False
    if abs(offset) < _clearance(car):
        return True
    heading = car.relative_heading_rad
    if abs(heading) < 0.5 or ego_speed - car.track_closing_speed_mps > 0.5:
        return False
    return abs(car.lateral_m) < _footprint_clearance(car)


def _passing_steering(observation: Observation, offset: float, x: np.ndarray, center: np.ndarray) -> float | None:
    if len(x) < 6:
        return None
    frame = observation.frame
    samples_at = np.arange(1, min(len(x) - 1, 8))
    lane_center = np.median(np.stack((center[samples_at - 1], center[samples_at], center[samples_at + 1])), axis=0)
    route = lane_center[:, None] + offset + np.array([-0.17, 0.0, 0.17])
    cols = np.searchsorted(_LATERAL, route).clip(0, len(_LATERAL) - 1)
    rows, ground_cols, visible = _ground_pixels(*frame.shape[:2])
    samples_at = samples_at[:, None]
    samples = frame[rows[samples_at], ground_cols[samples_at, cols]].astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    road = (visible[samples_at, cols] & (np.abs(red - green) <= 23)
            & (np.abs(blue - green) <= 26) & (green >= 14) & (green <= 245))
    if np.count_nonzero(road.all(axis=1)) < (len(road) + 1) // 2:
        return None
    forward = min(x[-1], 1.0 + 0.20 * observation.speed_mps)
    lateral = float(np.interp(forward, x[samples_at[:, 0]], lane_center)) + offset
    return math.atan(2 * _WHEELBASE_M * lateral / (forward ** 2 + lateral ** 2))


class OpponentGuard:
    def __init__(self) -> None:
        self.side = 0

    def apply(self, observation: Observation, action: Action) -> Action:
        if observation.phase != "race":
            self.side = 0
            return action
        nearby = [(car, _lane_offset(car)) for car in observation.opponents
                  if car.valid and 0 < car.range_m <= _PASS_RANGE_M + 0.5
                  and -_REJOIN_GAP_M < car.track_gap_m < _PASS_RANGE_M]
        if not nearby:
            self.side = 0
            return action

        speed = action.target_speed_mps
        steering = action.steering_rad
        passing = False
        ego_speed = max(0.0, observation.speed_mps)
        blockers = [(car, offset) for car, offset in nearby if _blocks_lane(car, offset, ego_speed)]
        if not any(abs(offset) < 1.1 for _, offset in nearby):
            self.side = 0
        if self.side or blockers:
            x, center = _centerline(observation.frame)
            if self.side:
                sides = (self.side,)
            else:
                leader, _ = min(blockers, key=lambda reading: reading[0].track_gap_m)
                preferred = -1 if leader.lateral_m > 0.12 else 1
                sides = (preferred, -preferred)
            offsets = (_PASS_OFFSET_M,)
            if ego_speed <= _CREEP_SPEED_MPS and any(
                ego_speed - car.track_closing_speed_mps < 0.15 and abs(car.relative_heading_rad) >= 0.5
                for car, _ in blockers
            ):
                offsets += (_CREEP_PASS_OFFSET_M,)
            for offset in offsets:
                for side in sides:
                    route_offset = side * offset
                    if not len(center) or any(
                        abs(car.lateral_m - (float(np.interp(car.longitudinal_m, x, center))
                                             + route_offset)) < _footprint_clearance(car)
                        for car, _ in nearby if car.track_gap_m > -0.85
                    ):
                        continue
                    candidate = _passing_steering(observation, route_offset, x, center)
                    if candidate is not None:
                        steering, self.side = candidate, side
                        passing = True
                        break
                if passing:
                    if offset == _CREEP_PASS_OFFSET_M:
                        speed = min(speed, _CREEP_SPEED_MPS)
                    break

        if passing and not blockers:
            # The base speed model slows when it sees the road off-center.
            # Use a bounded pass pace only after radar confirms lateral clearance.
            curve_speed = math.sqrt(3.5 * _WHEELBASE_M / max(0.01, abs(math.tan(steering))))
            traffic_speed = max(ego_speed - car.track_closing_speed_mps for car, _ in nearby)
            speed = max(speed, min(5.3, curve_speed, traffic_speed + 2.1))

        for car, offset in blockers:
            gap = min(car.longitudinal_m, car.track_gap_m) - (_CAR_LENGTH_M + car.length_m) / 2
            closing = max(0.0, car.track_closing_speed_mps)
            cap_distance = 0.35 + 0.10 * ego_speed + closing ** 2 / 10
            if gap <= cap_distance:
                lead_speed = max(0.0, ego_speed - car.track_closing_speed_mps)
                cap = max(0.0, lead_speed - 2 * max(0.0, 0.23 - gap))
                if passing and lead_speed < 0.15:
                    cap = max(cap, min(_CREEP_SPEED_MPS, 2 * max(0.0, gap - 0.15)))
                speed = min(speed, cap)

        for car, _ in nearby:
            lateral = car.lateral_m
            half_widths = (_CAR_WIDTH_M + car.width_m) / 2
            half_lengths = (_CAR_LENGTH_M + car.length_m) / 2
            if (abs(car.longitudinal_m) <= half_lengths + 0.25 * max(0.0, car.track_closing_speed_mps)
                    and half_widths / 2 <= abs(lateral) <= half_widths + 0.22 and lateral * steering > 0):
                travel = max(0.4, ego_speed * 0.25)
                clearance = max(0.0, abs(lateral) - half_widths - 0.16)
                limit = math.atan(2 * _WHEELBASE_M * clearance / travel ** 2)
                steering = math.copysign(min(abs(steering), limit), steering)

        if speed == action.target_speed_mps and steering == action.steering_rad:
            return action
        return replace(action, steering_rad=float(steering), target_speed_mps=float(speed))
