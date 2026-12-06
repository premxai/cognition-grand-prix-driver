"""Expose the starter checkpoints through the official Grand Prix worker ABI."""

from collections import deque
from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, CarState, Observation, OpponentReading, RaceSituation

from .config import TARGET_SPEED_MPS
from .fast_student_policy import (
    CHECKPOINT as FAST_STUDENT_CHECKPOINT,
    FAST_STUDENT_CONTROLLER,
    Driver as FastStudentDriver,
)
from .gpu_policy import CHECKPOINT as GRAND_PRIX_CHECKPOINT, Driver as GrandPrixDriver
from .model import make_policy
from .opponent_guard import OpponentGuard
from .rookie_policy import CHECKPOINT_NAME as ROOKIE_CHECKPOINT_NAME, Driver as RookieDriver
from .sim_adapter import Observation as ToyObservation, PracticeSim
from .track_model import TrackPolicy, load_track_policy
from .tyre_strategy import COMPOUNDS, choose_starting_tyre as default_starting_tyre, recommend_pit_action
from .vision_resnet_policy import (
    CHECKPOINT as VISION_RESNET_CHECKPOINT,
    TUNED_CONTROLLER,
    ControllerConfig,
    Driver as VisionResNetDriver,
)


class Driver:
    _planned_pit_lap: int | None = None

    def __init__(self, vision_controller: ControllerConfig = TUNED_CONTROLLER) -> None:
        self._recent_track_speeds: deque[float] = deque(maxlen=6)
        self._vision_controller = vision_controller
        self._opponent_guard = OpponentGuard()
        self._available_compounds = COMPOUNDS
        self.policy = None

    def choose_starting_tyre(self, race_info: dict) -> str:
        self._available_compounds = tuple(race_info.get("available_compounds") or COMPOUNDS)
        chooser = getattr(self.policy, "choose_starting_tyre", None)
        if callable(chooser):
            return chooser(race_info)
        return default_starting_tyre(race_info, planned_pit_lap=self._planned_pit_lap)

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError("Supply a directory containing a starter checkpoint")
        self._opponent_guard = OpponentGuard()
        fast_student_weights = weights_dir / FAST_STUDENT_CHECKPOINT
        if fast_student_weights.is_file():
            self.policy = FastStudentDriver(FAST_STUDENT_CONTROLLER)
            self.policy.load(weights_dir)
            self._warmup_vision()
            return
        vision_resnet_weights = weights_dir / VISION_RESNET_CHECKPOINT
        if vision_resnet_weights.is_file():
            self.policy = VisionResNetDriver(self._vision_controller)
            self.policy.load(weights_dir)
            self._warmup_vision()
            return
        grand_prix_weights = weights_dir / GRAND_PRIX_CHECKPOINT
        rookie_weights = weights_dir / ROOKIE_CHECKPOINT_NAME
        track_weights = weights_dir / "track.weights.npz"
        toy_weights = weights_dir / "toy.weights.json"
        checkpoints = (grand_prix_weights, rookie_weights, track_weights, toy_weights)
        count = sum(path.is_file() for path in checkpoints)
        if not count:
            names = ", ".join(path.name for path in (fast_student_weights, vision_resnet_weights, *checkpoints))
            raise FileNotFoundError(f"No starter checkpoint in {weights_dir}; expected one of: {names}")
        if count > 1:
            raise ValueError("Supply only one starter checkpoint")
        if grand_prix_weights.is_file():
            self.policy = GrandPrixDriver()
            self.policy.load(weights_dir)
        elif rookie_weights.is_file():
            self.policy = RookieDriver()
            self.policy.load(weights_dir)
        elif track_weights.is_file():
            self.policy = load_track_policy(track_weights)
        else:
            self.policy = make_policy(toy_weights)
        self._recent_track_speeds.clear()

    def _warmup_vision(self) -> None:
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        leader = OpponentReading(valid=True, range_m=2.0, longitudinal_m=2.0, track_gap_m=2.0,
                                 length_m=0.58, width_m=0.31)
        situation = RaceSituation(position=2, lap=2, total_laps=10, gap_ahead_m=2.0, gap_behind_m=None,
                                  grip_fraction=0.9, pit_window_open=True, pit_status="none", pit_requested=False,
                                  mandatory_stop_served=False)
        car_state = CarState(tyre_wear=0.3)
        for tick in range(3):
            self.drive(Observation(frame, 4.0, tick, "race", situation=situation, opponents=(leader,),
                                   car_state=car_state, previous_frame=frame if tick else None))
        if isinstance(self.policy, FastStudentDriver):
            self.drive(Observation(frame, 0.0, 0, "practice"))
            self.policy.reset()
        else:
            self.policy.controller.reset()
        self._opponent_guard = OpponentGuard()
        self._recent_track_speeds.clear()

    def drive(self, observation: Observation) -> Action:
        action = self._opponent_guard.apply(observation, self._drive(observation))
        if action.pit_request:
            return action
        try:
            pit, compound = recommend_pit_action(
                observation,
                planned_pit_lap=self._planned_pit_lap,
                available_compounds=self._available_compounds,
            )
        except (AttributeError, TypeError, ValueError):
            pit, compound = False, None
        if pit:
            return Action(action.steering_rad, action.target_speed_mps, pit_request=True, pit_compound=compound)
        return action

    def _drive(self, observation: Observation) -> Action:
        if isinstance(self.policy, (FastStudentDriver, GrandPrixDriver, VisionResNetDriver, RookieDriver)):
            return self.policy.drive(observation)
        if isinstance(self.policy, TrackPolicy):
            steer, speed = self.policy.act(observation.frame)
            self._recent_track_speeds.append(speed)
            recent_drop = max(self._recent_track_speeds) - speed
            straight_line_bonus = 2.1 * max(0.0, speed - recent_drop - 2.8)
            return Action(steer, min(4.0, speed + straight_line_bonus))
        camera = ToyObservation(observation.frame, observation.speed_mps)
        return Action(
            steering_rad=self.policy.act(camera) * PracticeSim.max_steer_rad,
            target_speed_mps=TARGET_SPEED_MPS,
        )
