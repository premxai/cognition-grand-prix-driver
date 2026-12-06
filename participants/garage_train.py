"""Fit a fresh Rookie checkpoint from the garage manifest's Godot training shards."""

import argparse
import json
from pathlib import Path

import numpy as np

from .rookie_policy import CHECKPOINT_NAME, Policy, camera_features, fit_policy


def training_shards(dataset: Path) -> list[dict]:
    manifest = json.loads((dataset / "manifest.json").read_text())
    train = set(manifest["split"]["train"]["shards"])
    test = set(manifest["split"]["test"]["shards"])
    rows = {row["path"]: row for row in manifest["shards"]}
    if not train or train & test or not train <= rows.keys():
        raise ValueError("Expected a nonempty manifest training split disjoint from test")
    selected = [row for name, row in rows.items() if name in train]
    if any(row["map"].casefold() == "zandvoort" for row in selected):
        raise ValueError("Zandvoort is held out")
    return [row for row in selected if row.get("renderer", manifest.get("renderer")) == "godot"]


def train(dataset: Path, weights_dir: Path) -> dict:
    features, labels, reports = [], [], []
    for row in training_shards(dataset):
        path = dataset / "shards" / row["path"]
        count = row["frames"]
        with np.load(path, allow_pickle=False) as archive:
            frames, speeds, actions = (archive[key] for key in ("frames", "speeds", "actions"))
        if (frames.shape != (count, 240, 320, 3) or frames.dtype != np.uint8
                or speeds.shape != (count,) or actions.shape != (count, 2)
                or not np.isfinite(speeds).all() or not np.isfinite(actions).all()):
            raise ValueError(f"{path}: expected paired Godot RGB frames, speeds and actions")
        usable = 0
        for frame, speed, action in zip(frames, speeds, actions):
            pair = camera_features(frame, float(speed))
            if pair is not None:
                features.extend(pair)
                steer, target = action
                labels.extend((action, (-steer, target)))
                usable += 1
        reports.append({"shard": row["path"], "map": row["map"], "frames": count, "usable_frames": usable})
    policy = fit_policy(np.asarray(features), np.asarray(labels))
    weights_dir.mkdir(parents=True, exist_ok=True)
    output = weights_dir / CHECKPOINT_NAME
    policy.save(output)
    Policy.load(output)
    return {"checkpoint": str(output), "training_examples": len(labels), "shards": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="verified dataset directory")
    parser.add_argument("--weights-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.weights_dir), indent=2))


if __name__ == "__main__":
    main()
