"""GP2 worker driver that hands steering to the known-track line follower while localisation is confident."""

from pathlib import Path

from simulation.grand_prix.policy import Action, Observation

from .known_track import KnownTrackFollower, LineConfig
from .worker_policy import Driver as WorkerDriver


class Driver(WorkerDriver):
    def __init__(self, line: LineConfig = LineConfig()) -> None:
        super().__init__()
        self._line = line
        self.follower = None
        self.used_line = False
        self.last_steer = 0.0

    def load(self, weights_dir: Path | None) -> None:
        self.follower = KnownTrackFollower(self._line)
        super().load(weights_dir)
        self.follower.reset()
        self.used_line = False
        self.last_steer = 0.0

    def drive(self, observation: Observation) -> Action:
        action = super().drive(observation)
        self.last_steer = float(action.steering_rad)
        return action

    def _drive(self, observation: Observation) -> Action:
        self.follower.observe(observation.frame, observation.speed_mps, self.last_steer)
        situation = observation.situation
        if situation is not None and getattr(situation, "pit_status", "none") not in ("none", None, ""):
            self.follower.locked = None
        if self.follower.locked is not None:
            self.used_line = True
            return self.follower.action(observation.speed_mps)
        if self.used_line:
            self.used_line = False
            controller = getattr(self.policy, "controller", None)
            if controller is not None and hasattr(controller, "reset"):
                controller.reset()
        return super()._drive(observation)
