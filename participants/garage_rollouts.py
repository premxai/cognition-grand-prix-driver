"""Collect reference and expert-mixed rollout frames on the three training circuits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from simulation.grand_prix.policy import Action
from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

from .rookie_policy import Driver as RookieDriver


TRACKS = ("Spielberg", "Silverstone", "Spa")


def collect(job):
    track, seed, expert_weights, learner_weights, output = job
    expert = RookieDriver()
    expert.load(expert_weights)
    learner = None
    if learner_weights is not None:
        from .garage_vision import Driver as VisionDriver

        learner = VisionDriver()
        learner.load(learner_weights)
    frames, speeds, actions = [], [], []
    rng = np.random.default_rng(seed)

    def drive(observation):
        reference = expert.drive(observation)
        frames.append(observation.frame.copy())
        speeds.append(observation.speed_mps)
        actions.append((reference.steering_rad, reference.target_speed_mps))
        if learner is None or rng.random() >= 0.25:
            return reference
        proposed = learner.drive(observation)
        steering = reference.steering_rad + np.clip(proposed.steering_rad - reference.steering_rad, -.05, .05)
        speed = reference.target_speed_mps + np.clip(proposed.target_speed_mps - reference.target_speed_mps, -.5, .5)
        return Action(float(steering), float(speed))

    lap = run_lap(drive, TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed), cutoff_s=150)
    path = output / f"{track}-{seed}-{'mixed' if learner else 'expert'}.npz"
    np.savez_compressed(path, frames=np.asarray(frames), speeds=np.asarray(speeds, dtype=np.float32),
                        actions=np.asarray(actions, dtype=np.float32), track=track, seed=seed)
    return {"path": str(path), "frames": len(frames), "result": lap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-weights", required=True, type=Path)
    parser.add_argument("--learner-weights", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if any(not 0 <= seed < 100 for seed in args.seeds):
        parser.error("Training seeds must be below 100 and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(track, seed, args.expert_weights, args.learner_weights, args.output)
            for seed in args.seeds for track in TRACKS]
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        for result in pool.map(collect, jobs):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
