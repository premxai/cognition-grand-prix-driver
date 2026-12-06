"""Fine-tune an ImageNet MobileNetV3-small on verified garage data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from .garage_train import training_shards
from .garage_vision import CHECKPOINT_FORMAT, IMAGE_SIZE, SPEED_MAX, SPEED_MIN, STEERING_LIMIT, VisionPolicy, resize
from .rookie_policy import VISION_CHECKPOINT_NAME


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


def train(dataset: Path, weights_dir: Path, epochs: int, batch_size: int) -> None:
    if epochs < 2 or batch_size < 2:
        raise ValueError("Need at least two epochs (frozen then fine-tuning) and batch size >= 2")
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer needs a CUDA GPU")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = VisionPolicy(pretrained=True).to(device, memory_format=torch.channels_last)
    model.backbone.requires_grad_(False)
    frames, train_indices, validation_indices, report = load_training_data(dataset, device)
    rgb, speed, action = frames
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
        shuffled = train_indices[torch.randperm(train_indices.numel(), device=device)]
        for indices in shuffled.split(batch_size):
            images, target = rgb[indices], action[indices]
            flipped = torch.rand(len(indices), device=device) < 0.5
            images[flipped] = images[flipped].flip(-1)
            target[flipped, 0] *= -1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model(images.contiguous(memory_format=torch.channels_last), speed[indices])
                loss = smooth_l1_loss(prediction, target, beta=0.1)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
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
    args = parser.parse_args()
    train(args.dataset, args.weights_dir, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
