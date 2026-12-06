"""Offline cross-entropy search for a shared ResNet-18 controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from simulation.grand_prix.policy import CarState, FrameHistory, Observation
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import wheel_track_excesses
from simulation.grand_prix import time_trial as sim

from participants.vision_resnet_policy import CHECKPOINT, ControllerConfig
from participants.worker_policy import Driver


TRAIN_TRACKS = ("Spielberg", "Silverstone", "Spa")
TRAIN_SEEDS = (7, 29)
CUTOFF_S = 240.0
MAX_STRIKES = 2
RACE_LAPS = 10
STRIKE_PENALTY_S = 60.0
BOUNDS = {
    "low_speed_gain": (0.85, 1.30),
    "high_speed_gain": (0.85, 1.30),
    "steering_smoothing": (0.0, 0.45),
    "speed_scale": (0.96, 1.26),
    "rise_smoothing": (0.0, 0.70),
    "strike_derate": (0.0, 0.15),
    "preview_weight": (0.0, 0.50),
    "brake_mps2": (3.0, 8.0),
    "lateral_mps2": (4.5, 13.0),
    "side_ray_weight": (0.0, 1.0),
}
LOW, HIGH = np.asarray(list(BOUNDS.values())).T


class Candidate(Driver):
    def __init__(self):
        report = json.loads(Path(os.environ["GP_CEM_REPORT"]).read_text())
        if report["best"] is None:
            raise ValueError("Search produced no eligible controller")
        super().__init__(ControllerConfig(**report["best"]["controller"]))


def controller_at(point):
    return ControllerConfig(**dict(zip(BOUNDS, (LOW + point * (HIGH - LOW)).tolist())))


def strikes(result):
    return result["track_limit_excursions"] + int(result["reason"] == "collision")


def feasible(result, required_laps):
    return result["laps"] == required_laps and strikes(result) <= MAX_STRIKES


def lap_cost(result):
    elapsed = result["lap_time_s"]
    if elapsed is None:
        fraction = min(max(result["progress_m"] / result["track_length_m"], 0.0), 1.0)
        elapsed = CUTOFF_S + 120.0 * (1.0 - fraction)
    return (elapsed + STRIKE_PENALTY_S * strikes(result)) / (result["track_length_m"] / 1000.0)


def run_race(drive, config):
    assets = sim.load_track_assets(config.map_name)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    length = geometry.length_m
    texture, origin = sim.pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right,
                                           seed=config.camera_seed)
    camera = sim.pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                               supersample=config.camera_supersample)
    history = FrameHistory()
    env = sim.make_env(assets, config)
    interval = config.control_interval_steps()
    steps_per_lap = int(CUTOFF_S / config.physics_timestep_s)
    excursions = laps = last_lap_step = elapsed = 0
    off_track = False
    traveled = previous_station = 0.0
    reason = "cutoff"
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": sim.start_pose_from_centerline(assets.centerline_widths)})
        params = env.unwrapped.sim.agents[0].params

        def project_wheel(x, y):
            projection = geometry.project(x, y)
            return projection.s_m, projection.lateral_m

        for step in range(RACE_LAPS * steps_per_lap):
            if step - last_lap_step >= steps_per_lap:
                break
            x, y, yaw = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta"))
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(x, y, yaw)
                observation = Observation(frame, float(state["linear_vels_x"][0]), tick, "practice",
                                          car_state=CarState(track_limit_strikes=excursions),
                                          previous_frame=history.advance(frame, tick))
                action = drive(observation)
                control = np.array([[action.steering_rad, min(action.target_speed_mps, 8.0)]])
            state, _, terminated, truncated, _ = env.step(control)
            elapsed = (step + 1) * config.physics_timestep_s
            if bool(state["collisions"][0]):
                reason = "collision"
                break

            x, y, yaw = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta"))
            station = geometry.project(x, y).s_m
            traveled += (station - previous_station + length / 2) % length - length / 2
            previous_station = station
            outside = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params)) > 1e-12
            if outside and not off_track:
                excursions += 1
                if excursions > MAX_STRIKES:
                    reason = "strike_constraint"
                    break
            off_track = outside
            sim_laps = int(env.unwrapped.lap_counts[0])
            if sim_laps > laps and traveled >= (laps + 0.9) * length:
                laps += 1
                last_lap_step = step + 1
                if laps == RACE_LAPS:
                    reason = "completed"
                    break
            # The bundled gym's finish flag stays high from lap two; physics can continue.
            if truncated or (terminated and sim_laps < 2):
                reason = "stopped"
                break
    finally:
        env.close()
    return {"track": config.map_name, "laps": laps, "track_limit_excursions": excursions, "reason": reason,
            "sim_time_s": round(elapsed, 3), "track_length_m": length, "progress_m": traveled}


def rollout(job):
    controller, weights_dir, track, seed, long_run = job
    driver = Driver(controller)
    driver.load(weights_dir)
    config = sim.TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed)
    if long_run:
        result = run_race(driver.drive, config)
        return {**result, "seed": seed, "strikes": strikes(result)}
    result = sim.run_lap(driver.drive, config, cutoff_s=CUTOFF_S)
    return {**result, "seed": seed, "strikes": strikes(result), "cost": lap_cost(result)}


def evaluate(pool, weights_dir, controllers, scenarios, long_run=False):
    jobs = ((controller, weights_dir, track, seed, long_run)
            for controller in controllers for track, seed in scenarios)
    results = iter(pool.map(rollout, jobs))
    return [[next(results) for _ in scenarios] for _ in controllers]


def search(weights_dir, output, seed, jobs, population, generations, finalists, vet_only=False):
    checkpoint_sha256 = sha256((weights_dir / CHECKPOINT).read_bytes()).hexdigest()
    baseline_cfg = ControllerConfig()
    baseline_point = (np.asarray([getattr(baseline_cfg, name) for name in BOUNDS]) - LOW) / (HIGH - LOW)
    center, spread = baseline_point.copy(), np.full(len(BOUNDS), 0.26)
    rng = np.random.default_rng(seed)
    scenarios = tuple(product(TRAIN_TRACKS, TRAIN_SEEDS))
    report = {"seed": seed, "population": population, "generations": generations, "bounds": BOUNDS,
              "tracks": TRAIN_TRACKS, "seeds": TRAIN_SEEDS, "max_strikes": MAX_STRIKES,
              "checkpoint_sha256": checkpoint_sha256,
              "baseline": None, "best": None, "history": [], "race_checks": []}
    if vet_only:
        report = json.loads(output.read_text())
        if report.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("Vetting report has a missing or mismatched checkpoint digest; "
                             "rerun the search without --vet-only for these weights")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        for generation in range(0 if vet_only else generations):
            points = np.clip(rng.normal(center, spread, size=(population, len(center))), 0, 1)
            points[0] = center
            configs = [controller_at(point) for point in points]
            if generation == 0:
                points[0], configs[0] = baseline_point, baseline_cfg
            rows = []
            for cfg, laps in zip(configs, evaluate(pool, weights_dir, configs, scenarios)):
                scores = {track: float(np.mean([lap["cost"] for lap in laps if lap["track"] == track]))
                          for track in TRAIN_TRACKS}
                rows.append({"controller": asdict(cfg), "laps": laps, "per_track": scores,
                             "objective": float(np.mean(list(scores.values()))),
                             "feasible": all(feasible(lap, 1) for lap in laps)})
            if generation == 0:
                report["baseline"] = rows[0]
            ranked = sorted((i for i, row in enumerate(rows) if row["feasible"]), key=lambda i: rows[i]["objective"])
            if ranked:
                elite = points[ranked[:max(2, population // 3)]]
                center = 0.25 * center + 0.75 * elite.mean(axis=0)
                spread = np.maximum(0.07, 0.25 * spread + 0.75 * elite.std(axis=0))
            report["history"].append(rows)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"generation {generation + 1}: best feasible "
                  f"{rows[ranked[0]]['objective']:.3f}" if ranked else f"generation {generation + 1}: none feasible",
                  flush=True)

        baseline = report["baseline"]
        ranked = sorted((row for gen in report["history"] for row in gen
                         if row["feasible"] and row["objective"] < baseline["objective"]
                         and all(row["per_track"][track] <= baseline["per_track"][track] for track in TRAIN_TRACKS)),
                        key=lambda row: row["objective"])
        checked = [row["controller"] for row in report["race_checks"]]
        for row in ranked:
            if report["best"] is not None or len(checked) >= finalists:
                break
            if row["controller"] in checked:
                continue
            cfg = ControllerConfig(**row["controller"])
            (races,) = evaluate(pool, weights_dir, [cfg], scenarios, long_run=True)
            passed = all(feasible(race, RACE_LAPS) for race in races)
            report["race_checks"].append({"controller": row["controller"], "races": races, "passed": passed})
            checked.append(row["controller"])
            if passed:
                report["best"] = row
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"training 10-lap strike gate: {'pass' if passed else 'fail'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON with every rollout and the best feasible controller")
    parser.add_argument("--seed", type=int, default=42, help="optimizer seed (not a simulation seed)")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--finalists", type=int, default=2, help="maximum candidates to vet in full races")
    parser.add_argument("--vet-only", action="store_true", help="reuse the completed one-lap screen in the output JSON")
    args = parser.parse_args()
    if args.jobs < 1 or args.population < 3 or args.generations < 1 or args.finalists < 0:
        parser.error("require at least one worker, three members and one generation, and nonnegative finalists")
    if not (args.weights_dir / CHECKPOINT).is_file():
        parser.error(f"--weights-dir must contain {CHECKPOINT}")
    search(args.weights_dir, args.output, args.seed, args.jobs, args.population, args.generations,
           args.finalists, args.vet_only)


if __name__ == "__main__":
    main()
