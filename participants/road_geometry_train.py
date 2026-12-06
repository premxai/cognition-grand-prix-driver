"""Fit a road geometry head without training on Zandvoort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
import math
import multiprocessing
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .road_geometry import CHECKPOINT, CURVATURE_SEGMENTS, FORMAT, FREE_DISTANCE_M, SEGMENT_M
from .vision_resnet_policy import Driver

TRAIN_TRACKS = ("Spielberg", "Silverstone", "Spa")


def replay_perturbations(geometry, seed, count, cameras):
    rng = np.random.default_rng(seed)
    for cam in range(cameras):
        samples = count // cameras + (count % cameras if cam == 0 else 0)
        for station in rng.uniform(0.0, geometry.length_m, samples):
            right, left = geometry.width_at(station)
            offset = float(np.clip(rng.normal(0.0, 0.38), -0.68 * right, 0.68 * left))
            x, y, heading = geometry.point_at(station, offset)
            yaw = heading + rng.uniform(-0.28, 0.28)
            speed = rng.uniform(0.5, 5.4)
            yield x, y, yaw, speed


def geometry_label(geometry, x, y, yaw):
    position = geometry.project(x, y)
    s = position.s_m
    headings = [geometry.point_at(s + i * SEGMENT_M)[2] for i in range(CURVATURE_SEGMENTS + 1)]
    heading = math.remainder(headings[0] - yaw, math.tau)
    curvature = np.diff(np.unwrap(headings)) / SEGMENT_M
    free_distance = FREE_DISTANCE_M
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    for distance in np.arange(0.5, FREE_DISTANCE_M, 0.5):
        projected = geometry.project(x + distance * cos_yaw, y + distance * sin_yaw)
        right, left = geometry.width_at(projected.s_m)
        if not -right <= projected.lateral_m <= left:
            free_distance = distance
            break
    return np.array([position.lateral_m, heading, *curvature, free_distance], dtype=np.float32)


def _features_for_track(job):
    from simulation.grand_prix import pov
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import load_track_assets

    args, row = job
    track = row["map"]
    driver = Driver()
    driver.load(args.base_weights)
    geometry = TrackGeometry(*load_track_assets(track).centerline_widths.T)
    with ZipFile(args.garage) as archive:
        payload = archive.read("shards/" + row["path"])
    with np.load(BytesIO(payload), allow_pickle=False) as shard:
        count = row["perturbations"]
        frames = shard["frames"][:count]
        speeds = shard["speeds"][:count]
        episodes = shard["episode_ids"][:count]
    cameras = len(np.unique(episodes))
    if not np.all(episodes < 0):
        raise ValueError(f"{track}: expected perturbation frames before the rollout")
    poses = np.asarray(list(replay_perturbations(geometry, row["seed"], count, cameras)))
    if not np.array_equal(speeds, poses[:, 3].astype(speeds.dtype)):
        raise ValueError(f"{track}: replay does not reproduce the stored speeds")
    targets = np.stack([geometry_label(geometry, x, y, yaw) for x, y, yaw, _ in poses])
    features, labels = [], []

    def append(frame, label):
        for mirror in (False, True):
            source = frame[:, ::-1] if mirror else frame
            vector = driver.inference.extract_features(source, 0.0, driver.weights)
            features.append(vector[:-2].copy())
            labels.append(np.r_[-label[:-1], label[-1]] if mirror else label)

    for frame, label in zip(frames, targets, strict=True):
        append(frame, label)
    if args.sim_samples:
        from gp_harness.replica import ReplicaCamera, build_texture

        stock_texture = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right,
                                          seed=row["seed"])
        stock = pov.PovCamera(*stock_texture, width=160, height=120)
        replica = ReplicaCamera(*build_texture(geometry, track, seed=row["seed"], jitter=0.25))
        indices = np.random.default_rng(row["seed"] + 1).choice(count, args.sim_samples, replace=False)
        for i in indices:
            x, y, yaw, _ = poses[i]
            append(stock.render(x, y, yaw), targets[i])
            append(replica.render(x, y, yaw), targets[i])
    print(f"{track}: replay verified for {count} garage poses; {len(features)} feature rows", flush=True)
    return np.asarray(features), np.asarray(labels)


def fit_head(features, labels, regularization):
    mean = features.mean(axis=0, dtype=np.float64)
    scale = np.maximum(features.std(axis=0, dtype=np.float64), 0.01)
    design = (features - mean) / scale
    bias = labels.mean(axis=0, dtype=np.float64)
    gram = design.T @ design
    gram.flat[::len(gram) + 1] += regularization * len(design)
    weight = np.linalg.solve(gram, design.T @ (labels - bias)) / scale[:, None]
    return weight.astype(np.float32), (bias - mean @ weight).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garage", type=Path, required=True, help="expanded garage dataset ZIP")
    parser.add_argument("--base-weights", type=Path, required=True, help="directory containing the pinned GP2 weights")
    parser.add_argument("--output", type=Path, required=True, help="staging directory for the geometry head")
    parser.add_argument("--sim-samples", type=int, default=1600, help="rerender this many poses per track per sim")
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1 or args.sim_samples < 0 or args.ridge <= 0 or not math.isfinite(args.ridge):
        parser.error("use positive jobs and ridge, and nonnegative sim samples")
    with ZipFile(args.garage) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    rows = [next(row for row in manifest["shards"] if row["map"] == track and row["segment_type"] == "map_reference")
            for track in TRAIN_TRACKS]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as executor:
        tracks = list(executor.map(_features_for_track, [(args, row) for row in rows]))
    features, labels = (np.concatenate(values) for values in zip(*tracks))
    weight, bias = fit_head(features, labels, args.ridge)
    rmse = np.sqrt(np.mean(np.square(features @ weight + bias - labels), axis=0))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / CHECKPOINT, format=FORMAT, weight=weight, bias=bias)
    print(f"Training RMSE (offset m, heading rad, signed curvature rad/m, free distance m): {rmse}", flush=True)
    print(args.output / CHECKPOINT)


if __name__ == "__main__":
    main()
