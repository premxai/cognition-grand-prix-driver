"""Race-only speed matching and visually checked passing."""

from dataclasses import replace
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation, OpponentReading

from .cv_planner import RoadPreview, _LATERAL, _road_mask, _tick_preview


_CAR_LENGTH_M = 0.58
_CAR_WIDTH_M = 0.31
_WHEELBASE_M = 0.33
_PASS_OFFSET_M = 0.58
_PASS_RANGE_M = 4.8
_REJOIN_GAP_M = 1.3


def _lane_offset(car: OpponentReading) -> float:
    half_heading = max(-0.6, min(0.6, car.relative_heading_rad / 2))
    return car.lateral_m - car.longitudinal_m * math.tan(half_heading)


def _clearance(car: OpponentReading) -> float:
    return (_CAR_WIDTH_M + car.width_m) / 2 + 0.10


def _is_oncoming_or_spun(car: OpponentReading, ego_speed: float) -> bool:
    return (
        car.longitudinal_m > 0.0
        and (
            abs(car.relative_heading_rad) > 1.3
            or car.track_closing_speed_mps > ego_speed + 0.8
        )
    )


def _passing_steering(
    observation: Observation,
    side: int,
    x: np.ndarray,
    center: np.ndarray,
    preview: RoadPreview,
) -> float | None:
    if len(x) < 6:
        return None
    frame = observation.frame
    samples_at = np.arange(1, min(len(x) - 1, 8))
    lane_center = np.median(
        np.stack((center[samples_at - 1], center[samples_at], center[samples_at + 1])),
        axis=0,
    )
    route = lane_center[:, None] + side * _PASS_OFFSET_M + np.array([-0.18, 0.0, 0.18])
    cols = np.searchsorted(_LATERAL, route).clip(0, len(_LATERAL) - 1)
    rows, ground_cols, visible = preview.ground_pixels
    samples_at = samples_at[:, None]
    samples = frame[rows[samples_at], ground_cols[samples_at, cols]]
    road = visible[samples_at, cols] & _road_mask(samples, preview.profile)
    if np.count_nonzero(road.all(axis=1)) < max(2, (len(road) * 3 + 4) // 5):
        return None
    forward = min(x[-1], 1.0 + 0.20 * observation.speed_mps)
    lateral = float(np.interp(forward, x[samples_at[:, 0]], lane_center)) + side * _PASS_OFFSET_M
    return math.atan(2 * _WHEELBASE_M * lateral / (forward ** 2 + lateral ** 2))


class OpponentGuard:
    def __init__(self) -> None:
        self.side = 0

    def apply(self, observation: Observation, action: Action) -> Action:
        if observation.phase != "race":
            self.side = 0
            return action
        nearby = [
            (car, _lane_offset(car))
            for car in observation.opponents
            if car.valid
            and 0 < car.range_m <= _PASS_RANGE_M + 0.5
            and -_REJOIN_GAP_M < car.track_gap_m < _PASS_RANGE_M
        ]
        if not nearby:
            self.side = 0
            return action

        speed = action.target_speed_mps
        steering = action.steering_rad
        passing = False
        ego_speed = max(0.0, observation.speed_mps)

        blockers = [
            (car, offset)
            for car, offset in nearby
            if car.longitudinal_m > 0
            and car.track_gap_m > 0
            and abs(offset) < _clearance(car)
        ]

        # Rejoin hysteresis: keep self.side locked until cleared past -1.2 m.
        if not any(
            car.track_gap_m > -1.2 and abs(offset) < 1.1
            for car, offset in nearby
        ):
            self.side = 0

        # Abort an active pass before entering a sharp corner if not yet side-by-side.
        if self.side and abs(action.steering_rad) >= 0.10:
            side_by_side = any(
                -0.75 <= car.track_gap_m <= 0.70 and abs(car.lateral_m) < 1.0
                for car, _ in nearby
            )
            if not side_by_side:
                self.side = 0

        # Identify spun/reversed/oncoming hazards ahead and avoid passing into their nose.
        hazards = [car for car, _ in nearby if _is_oncoming_or_spun(car, ego_speed)]
        blocked_sides: set[int] = set()
        for car in hazards:
            nose_lat = math.sin(car.relative_heading_rad)
            if abs(nose_lat) > 0.15:
                blocked_sides.add(1 if nose_lat > 0 else -1)

        # Only initiate a new pass on straights (abs(steering) < 0.08); continue an active pass.
        can_start_pass = abs(action.steering_rad) < 0.08
        if self.side or (blockers and can_start_pass):
            preview = _tick_preview.get()
            if preview is None or preview.frame is not observation.frame:
                preview = RoadPreview(observation.frame)
            x, center = preview.centerline
            if self.side:
                sides = (self.side,)
            else:
                leader, _ = min(blockers, key=lambda reading: reading[0].track_gap_m)
                preferred = -1 if leader.lateral_m > 0.12 else 1
                sides = (preferred, -preferred)
            route_center = float(np.median(center[:5])) if len(center) else 0.0
            for side in sides:
                if side in blocked_sides:
                    continue
                if not len(center) or any(
                    offset * side > -0.20
                    and abs(offset - (route_center + side * _PASS_OFFSET_M)) < _clearance(car)
                    for car, offset in nearby
                    if car.track_gap_m > -1.2
                ):
                    continue
                candidate = _passing_steering(observation, side, x, center, preview)
                if candidate is not None:
                    steering, self.side = candidate, side
                    passing = True
                    break

        if passing and not hazards and abs(action.steering_rad) < 0.08:
            pass_blocked = any(
                car.longitudinal_m > 0
                and car.track_gap_m > 0
                and min(abs(offset), abs(car.lateral_m)) < _clearance(car) + 0.04
                for car, offset in nearby
            )
            if not pass_blocked:
                # Complete straight passes briskly before the next braking zone.
                curve_speed = math.sqrt(3.5 * _WHEELBASE_M / max(0.01, abs(math.tan(steering))))
                traffic_speed = max(ego_speed - car.track_closing_speed_mps for car, _ in nearby)
                speed = max(speed, min(7.0, curve_speed, traffic_speed + 2.8))

        # Early brake for spun/reversed/oncoming rivals directly blocking our path.
        for car in hazards:
            gap = min(car.longitudinal_m, max(0.0, car.track_gap_m)) - (_CAR_LENGTH_M + car.length_m) / 2
            closing = max(0.0, car.track_closing_speed_mps)
            cap_distance = 0.70 + 0.18 * ego_speed + closing ** 2 / 6.5
            if gap <= cap_distance and abs(car.lateral_m) < _clearance(car):
                if gap <= 0.60:
                    speed = 0.0
                else:
                    speed = min(speed, max(0.0, 1.5 * (gap - 0.60)))

        # Longitudinal speed cap: check both projected lane offset and actual lateral overlap.
        in_curve = abs(action.steering_rad) > 0.06
        if passing:
            follow_blockers = [
                (car, offset)
                for car, offset in nearby
                if car.longitudinal_m > 0
                and car.track_gap_m > 0
                and (
                    min(abs(offset), abs(car.lateral_m)) < _clearance(car)
                    or (
                        (in_curve or abs(car.relative_heading_rad) > 0.18)
                        and min(abs(offset), abs(car.lateral_m)) < _clearance(car) + 0.14
                    )
                )
            ]
        else:
            follow_blockers = [
                (car, offset)
                for car, offset in nearby
                if car.longitudinal_m > 0
                and car.track_gap_m > 0
                and (
                    min(abs(offset), abs(car.lateral_m)) < _clearance(car)
                    or (
                        (in_curve or abs(car.relative_heading_rad) > 0.15 or car.track_gap_m < 2.5)
                        and min(abs(offset), abs(car.lateral_m)) < _clearance(car) + 0.20
                    )
                )
            ]
        for car, _ in follow_blockers:
            gap = min(car.longitudinal_m, car.track_gap_m) - (_CAR_LENGTH_M + car.length_m) / 2
            closing = max(0.0, car.track_closing_speed_mps)
            if passing:
                desired_gap = 0.50 + 0.08 * ego_speed
                cap_distance = desired_gap + 0.45 + closing ** 2 / 7.0
            else:
                desired_gap = 0.85 + 0.14 * ego_speed
                cap_distance = desired_gap + 0.70 + closing ** 2 / 6.0
            if gap <= cap_distance:
                lead_speed = max(0.0, ego_speed - car.track_closing_speed_mps)
                margin_err = max(0.0, desired_gap - gap)
                safe_speed = max(0.0, lead_speed - 3.2 * margin_err - 1.0 * closing)
                if gap < 0.45 and closing > 0.2:
                    safe_speed = 0.0
                elif gap < 0.45:
                    safe_speed = min(safe_speed, max(0.0, lead_speed - 2.0))
                speed = min(speed, safe_speed)

        # Side-by-side anti-swipe steering clamp.
        for car, _ in nearby:
            lateral = car.lateral_m
            half_widths = (_CAR_WIDTH_M + car.width_m) / 2
            half_lengths = (_CAR_LENGTH_M + car.length_m) / 2
            if (
                abs(car.longitudinal_m) <= half_lengths + 0.35 + 0.25 * max(0.0, car.track_closing_speed_mps)
                and half_widths / 2 <= abs(lateral) <= half_widths + 0.30
                and lateral * steering > 0
            ):
                travel = max(0.4, ego_speed * 0.25)
                clearance = max(0.0, abs(lateral) - half_widths - 0.22)
                limit = math.atan(2 * _WHEELBASE_M * clearance / travel ** 2)
                steering = math.copysign(min(abs(steering), limit), steering)

        if speed == action.target_speed_mps and steering == action.steering_rad:
            return action
        return replace(action, steering_rad=float(steering), target_speed_mps=float(speed))
