"""Race-only safety filter for the base policy's speed and steering."""

from dataclasses import replace
import math

from simulation.grand_prix.policy import Action, Observation


_CAR_LENGTH_M = 0.58
_CAR_WIDTH_M = 0.31
_WHEELBASE_M = 0.33
_HEADWAY_S = 0.65
_GAP_RECOVERY_S = 0.50
_BUFFER_M = 0.20
_MERGE_LOOKAHEAD_S = 0.30


def guard_action(observation: Observation, action: Action) -> Action:
    if observation.phase != "race":
        return action

    speed = action.target_speed_mps
    steering = action.steering_rad
    ego_speed = max(0.0, observation.speed_mps)
    reach = 1.0 + 1.35 * ego_speed
    for car in observation.opponents:
        if not car.valid or not 0 < car.range_m <= reach:
            continue

        nose = car.longitudinal_m
        half_lengths = (_CAR_LENGTH_M + car.length_m) / 2
        half_widths = (_CAR_WIDTH_M + car.width_m) / 2
        lateral = car.lateral_m
        # On a bend, two cars following the same arc are offset in ego's frame.
        bend_offset = nose * math.tan(max(-0.75, min(0.75, car.relative_heading_rad / 2)))
        same_lane = min(abs(lateral), abs(lateral - bend_offset)) <= half_widths + _BUFFER_M
        if nose > 0 and car.track_gap_m > 0 and same_lane:
            lead_speed = max(0.0, ego_speed - car.track_closing_speed_mps)
            gap = min(nose, car.track_gap_m) - half_lengths
            desired_gap = _BUFFER_M + _HEADWAY_S * lead_speed
            cap = lead_speed + (gap - desired_gap) / _GAP_RECOVERY_S
            speed = min(speed, max(0.0, cap))

        # Limit a turn into an immediate side overlap; do not steer away from
        # a centered leader (the base controller still needs to follow bends).
        if (abs(nose) <= half_lengths + _MERGE_LOOKAHEAD_S * max(0.0, car.track_closing_speed_mps)
                and half_widths / 2 <= abs(lateral) <= half_widths + 2 * _BUFFER_M
                and lateral * steering > 0):
            travel = max(0.4, ego_speed * _MERGE_LOOKAHEAD_S)
            clearance = max(0.0, abs(lateral) - half_widths - _BUFFER_M)
            limit = math.atan(2 * _WHEELBASE_M * clearance / travel ** 2)
            steering = math.copysign(min(abs(steering), limit), steering)

    if speed == action.target_speed_mps and steering == action.steering_rad:
        return action
    return replace(action, steering_rad=steering, target_speed_mps=speed)
