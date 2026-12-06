"""Refit only the distilled student's speed readout using paired RGB augmentations."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .fast_student_policy import CHECKPOINT, _StudentInference, load_weights, resize_frames_hw
from .vision_resnet_policy import _limit_blas_threads


def lighting_variant(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    level = np.arange(256, dtype=np.float64)[:, None] / 255.0
    gamma = rng.uniform(0.75, 1.33)
    contrast = rng.uniform(0.7, 1.3)
    brightness = rng.uniform(-20.0, 20.0)
    tint = rng.uniform(-12.0, 12.0, size=3)
    lut = (255.0 * level**gamma - 127.5) * contrast + 127.5 + brightness + tint
    lut = np.clip(np.rint(lut), 0, 255).astype(np.uint8)
    return np.take_along_axis(lut[:, None, :], frame, axis=0)


class SpeedFit:
    def __init__(self, size: int) -> None:
        self.gram = np.zeros((size + 1, size + 1), dtype=np.float64)
        self.rhs = np.zeros(size + 1, dtype=np.float64)
        self.total_weight = 0.0
        self.feature = np.ones(size + 1, dtype=np.float64)

    def add(self, hidden: np.ndarray, residual: float, weight: float = 1.0) -> None:
        self.feature[:-1] = hidden
        self.gram += weight * np.outer(self.feature, self.feature)
        self.rhs += (weight * residual) * self.feature
        self.total_weight += weight

    def correction(self, ridge: float) -> np.ndarray:
        if self.total_weight == 0 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("fit needs samples and positive finite regularization")
        return np.linalg.solve(self.gram / self.total_weight + ridge * np.eye(len(self.rhs)),
                               self.rhs / self.total_weight)


def refit(checkpoint: Path, shards: list[Path], output_dir: Path, *, variants: int, seed: int, ridge: float) -> Path:
    if variants < 1:
        raise ValueError("variants must be positive")
    output = output_dir / CHECKPOINT
    if output.resolve() == checkpoint.resolve() or (output.exists() and os.path.samefile(checkpoint, output)):
        raise ValueError("output must not overwrite the original checkpoint")

    _limit_blas_threads()
    arch, weights, _, _ = load_weights(checkpoint)
    inference = _StudentInference(arch)
    fit = SpeedFit(arch.hidden2)
    rng = np.random.default_rng(seed)
    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            frames, speeds = data["frames"], data["speeds"]
        if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
                or speeds.shape != (len(frames),) or not np.isfinite(speeds).all()):
            raise ValueError(f"{shard} requires uint8 RGB frames and one finite speed per frame")
        for frame, speed in zip(resize_frames_hw(frames, arch.height, arch.width), speeds):
            clean_prediction = float(inference.predict(frame, float(speed), weights)[1])
            fit.add(inference.hidden2, 0.0, weight=2.0 * variants)
            for _ in range(variants):
                prediction = float(inference.predict(lighting_variant(frame, rng), float(speed), weights)[1])
                fit.add(inference.hidden2, clean_prediction - prediction)
    delta = fit.correction(ridge)
    with np.load(checkpoint, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["head.4.weight"][:, 1] += delta[:-1]
    arrays["head.4.bias"][1] += delta[-1]
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=output_dir, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            np.savez_compressed(temporary, **arrays)
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="NPZ training shards with frames and speeds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--ridge", type=float, default=0.001)
    args = parser.parse_args()
    print(refit(args.checkpoint, args.data, args.output_dir, variants=args.variants,
                seed=args.seed, ridge=args.ridge))


if __name__ == "__main__":
    main()
