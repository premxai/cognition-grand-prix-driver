"""Fine-tune an ImageNet MobileNetV3-small on verified garage data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from .garage_rollouts import TRACKS
from .garage_train import training_shards
from .garage_vision import CHECKPOINT_FORMAT, IMAGE_SIZE, SPEED_MAX, SPEED_MIN, STEERING_LIMIT, VisionPolicy, resize
from .rookie_policy import VISION_CHECKPOINT_NAME


def rollout_group(archive, path: Path) -> tuple[str, int]:
    track, seed = archive["track"].item(), archive["seed"].item()
    if track not in TRACKS or not 0 <= seed < 100:
        raise ValueError(f"{path}: expected a public training circuit and seed")
    return track, seed


def validate_rollout_split(fit: list[Path], validation: list[Path]) -> None:
    def groups(paths):
        keys = set()
        for path in paths:
            with np.load(path, allow_pickle=False) as archive:
                keys.add(rollout_group(archive, path))
        return keys

    if not fit or groups(fit) & groups(validation):
        raise ValueError("Expected disjoint fit and validation rollout groups (circuit, seed)")


def load_rollout_data(paths: list[Path], device: torch.device):
    frames, speeds, labels = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            rollout_group(archive, path)
            rgb, speed, actions = (archive[key] for key in ("frames", "speeds", "actions"))
        if (rgb.shape != (len(rgb), 120, 160, 3) or rgb.dtype != np.uint8
                or speed.shape != (len(rgb),) or actions.shape != (len(rgb), 2)
                or not len(rgb) or not np.isfinite(speed).all() or not np.isfinite(actions).all()):
            raise ValueError(f"{path}: invalid public rollout arrays")
        steering = actions[:, 0]
        boost = 1.5 * np.maximum(0, 1 - abs(steering) / 0.15)
        target = actions[:, 1]
        base = np.where(target >= 4.5 + boost, target - boost,
                        np.where(target > 3.5, (target + 3.5 * boost) / (1 + boost), target))
        frames.extend(resize(batch) for batch in torch.from_numpy(rgb).split(256))
        speeds.append(torch.from_numpy(speed))
        labels.append(torch.from_numpy(np.column_stack((
            steering.clip(-STEERING_LIMIT, STEERING_LIMIT) / STEERING_LIMIT,
            (base.clip(SPEED_MIN, SPEED_MAX) - SPEED_MIN) / (SPEED_MAX - SPEED_MIN),
        ))).float())
    return tuple(torch.cat(items).to(device) for items in (frames, speeds, labels))


def load_training_data(dataset: Path, device: torch.device):
    rows = training_shards(dataset)
    rng = np.random.default_rng(42)
    validation = {
        rng.choice(sorted(row["path"] for row in rows if row["map"] == track))
        for track in sorted({row["map"] for row in rows})
    }
    count = sum(row["frames"] for row in rows)
    frames = torch.empty((count, 3, *IMAGE_SIZE), dtype=torch.uint8)
    speeds = torch.empty(count)
    labels = torch.empty((count, 2))
    groups = {"train": [], "validation": []}
    offset = 0
    for row in rows:
        with np.load(dataset / "shards" / row["path"], allow_pickle=False) as shard:
            rgb, speed, action = (shard[key] for key in ("frames", "speeds", "actions"))
        size = row["frames"]
        if (rgb.shape != (size, 240, 320, 3) or rgb.dtype != np.uint8 or speed.shape != (size,)
                or action.shape != (size, 2) or not np.isfinite(speed).all() or not np.isfinite(action).all()):
            raise ValueError(f"{row['path']}: invalid Godot demonstration arrays")
        for begin in range(0, size, 256):
            end = min(begin + 256, size)
            frames[offset + begin:offset + end] = resize(torch.from_numpy(rgb[begin:end]))
        indices = slice(offset, offset + size)
        speeds[indices] = torch.from_numpy(speed)
        labels[indices, 0] = torch.from_numpy(action[:, 0]).clamp(-STEERING_LIMIT, STEERING_LIMIT) / STEERING_LIMIT
        labels[indices, 1] = (torch.from_numpy(action[:, 1]).clamp(SPEED_MIN, SPEED_MAX) - SPEED_MIN) / (
            SPEED_MAX - SPEED_MIN
        )
        group = "validation" if row["path"] in validation else "train"
        groups[group].append((row["path"], offset, offset + size))
        offset += size
        print(json.dumps({"cached": row["path"], "frames": size, "group": group}), flush=True)
    if any(not group for group in groups.values()):
        raise ValueError("Expected disjoint, nonempty fit and validation groups")
    train, val = (
        torch.cat([torch.arange(begin, end) for _, begin, end in groups[key]]).to(device)
        for key in ("train", "validation")
    )
    report = {key: {"shards": [x[0] for x in group], "frames": sum(b - a for _, a, b in group)}
              for key, group in groups.items()}
    return tuple(tensor.to(device) for tensor in (frames, speeds, labels)), train, val, report


def train(dataset: Path, weights_dir: Path, epochs: int, batch_size: int, *,
          initial: Path | None = None, rollouts: list[Path] | None = None,
          validation_rollouts: list[Path] | None = None) -> None:
    if epochs < 2 or batch_size < 2:
        raise ValueError("Need at least two epochs (frozen then fine-tuning) and batch size >= 2")
    if validation_rollouts:
        validate_rollout_split(rollouts or [], validation_rollouts)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer needs a CUDA GPU")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = VisionPolicy(pretrained=initial is None).to(device, memory_format=torch.channels_last)
    if initial is not None:
        checkpoint = torch.load(initial / VISION_CHECKPOINT_NAME, map_location="cpu", weights_only=True)
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise ValueError(f"Expected {CHECKPOINT_FORMAT} checkpoint")
        model.load_state_dict(checkpoint["state_dict"])
    model.backbone.requires_grad_(False)
    frames, train_indices, validation_indices, report = load_training_data(dataset, device)
    rgb, speed, action = frames
    if rollouts:
        rollout_rgb, rollout_speed, rollout_action = load_rollout_data(rollouts, device)
        rollout_indices = torch.arange(len(rollout_rgb), device=device) + len(rgb)
        rgb, speed, action = (torch.cat(pair) for pair in
                              zip((rgb, speed, action), (rollout_rgb, rollout_speed, rollout_action)))
        report["rollouts"] = {"paths": [str(path) for path in rollouts], "frames": len(rollout_indices)}
    if validation_rollouts:
        val_rgb, val_speed, val_action = load_rollout_data(validation_rollouts, device)
        report["validation_rollouts"] = {"paths": [str(path) for path in validation_rollouts], "frames": len(val_rgb)}
    optimizer = torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": 1e-3},
        {"params": model.backbone[-4:].parameters(), "lr": 1e-4},
    ])
    scaler = torch.amp.GradScaler("cuda")
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = weights_dir / VISION_CHECKPOINT_NAME
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        model.backbone.eval()
        if epoch >= 1:
            model.backbone[-4:].requires_grad_(True)
            model.backbone[-4:].train()
        epoch_indices = train_indices
        if rollouts:
            godot = train_indices[torch.randperm(len(train_indices), device=device)[:len(rollout_indices) // 3]]
            epoch_indices = torch.cat((godot, rollout_indices))
        shuffled = epoch_indices[torch.randperm(epoch_indices.numel(), device=device)]
        for indices in shuffled.split(batch_size):
            images, target = rgb[indices], action[indices]
            flipped = torch.rand(len(indices), device=device) < 0.5
            images[flipped] = images[flipped].flip(-1)
            target[flipped, 0] *= -1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model(images.contiguous(memory_format=torch.channels_last), speed[indices])
                error = smooth_l1_loss(prediction, target, beta=0.1, reduction="none")
                loss = (4 * error[:, 0] + error[:, 1]).mean() if rollouts else error.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            if validation_rollouts:
                for images, mps, target in zip(val_rgb.split(batch_size), val_speed.split(batch_size),
                                               val_action.split(batch_size)):
                    result = model(images.contiguous(memory_format=torch.channels_last), mps)
                    error = smooth_l1_loss(result, target, beta=0.1, reduction="none")
                    validation_loss += (4 * error[:, 0] + error[:, 1]).sum().item()
                validation_loss /= len(val_rgb)
            else:
                for indices in validation_indices.split(batch_size):
                    prediction = model(rgb[indices].contiguous(memory_format=torch.channels_last), speed[indices])
                    validation_loss += smooth_l1_loss(prediction, action[indices], beta=0.1, reduction="sum").item()
                validation_loss /= 2 * validation_indices.numel()
        if epoch >= 1 and validation_loss < best:
            best = validation_loss
            torch.save({"format": CHECKPOINT_FORMAT, "state_dict": model.state_dict()}, checkpoint)
        print(json.dumps({"epoch": epoch + 1, "fine_tuning": epoch >= 1, "validation_loss": validation_loss,
                          "best_fine_tuned_validation_loss": None if epoch == 0 else best}), flush=True)
    if best == float("inf"):
        raise RuntimeError("No fine-tuned checkpoint was saved")
    print(json.dumps({"checkpoint": str(checkpoint), "validation_loss": best,
                      "gpu": torch.cuda.get_device_name(device), **report}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--rollouts", type=Path, nargs="+")
    parser.add_argument("--validation-rollouts", type=Path, nargs="+")
    args = parser.parse_args()
    train(args.dataset, args.weights_dir, args.epochs, args.batch_size, initial=args.initial, rollouts=args.rollouts,
          validation_rollouts=args.validation_rollouts)


if __name__ == "__main__":
    main()
