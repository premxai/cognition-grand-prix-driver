"""Generate multi-seed demos and train/export the ResNet-18 (layer3) driving model on GPU."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .vision_resnet_policy import (
    BLOCKS,
    CHECKPOINT,
    FEATURES,
    FORMAT,
    HIDDEN1,
    HIDDEN2,
    MEAN,
    PROJ_CHANNELS,
    SPEED_SCALE,
    STD,
    STEER_SCALE,
    _Inference,
    resize_frames,
)

FIT_TRACKS = ("Spielberg", "Silverstone", "Spa")


def fast_map_teacher(
    geometry,
    x: float,
    y: float,
    yaw: float,
    speed: float,
    *,
    max_speed: float = 7.4,
    lateral_accel: float = 4.0,
    braking: float = 5.4,
) -> tuple[float, float]:
    """Curvature-aware pure-pursuit map teacher."""
    progress = geometry.project(x, y).s_m
    lookahead = float(np.clip(0.85 + 0.16 * speed, 0.95, 1.75))
    goal_x, goal_y, _ = geometry.point_at(progress + lookahead, 0.0)
    dx, dy = goal_x - x, goal_y - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    pursuit = 2.0 * lateral / max(dx * dx + dy * dy, 0.05)
    steering = float(np.clip(math.atan(0.33 * pursuit), -0.4, 0.4))

    distances = np.arange(0.0, 9.0, 1.0)
    points = np.array([geometry.point_at(progress + d, 0.0)[:2] for d in distances])
    headings = np.arctan2(*np.diff(points, axis=0).T[::-1])
    bend = np.abs(np.diff(np.unwrap(headings)))
    corner_speed = np.sqrt(lateral_accel / np.maximum(bend, 1e-4))
    approach_speed = np.sqrt(corner_speed**2 + braking * np.maximum(0.0, distances[1:-1] - 0.7))
    speed_limit = math.sqrt((lateral_accel + 0.2) / max(abs(pursuit), 1e-4))
    target_speed = float(np.clip(min(max_speed, float(approach_speed.min()), speed_limit), 1.0, max_speed))
    return steering, target_speed


def _generate_one_shard(job: dict) -> dict:
    from simulation.grand_prix import pov
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import (
        TimeTrialConfig,
        load_track_assets,
        make_env,
        start_pose_from_centerline,
    )

    track = job["track"]
    seed = int(job["seed"])
    samples = int(job["samples"])
    max_speed = float(job["max_speed"])
    lateral_accel = float(job["lateral_accel"])
    braking = float(job["braking"])
    out_path = Path(job["output"])

    cfg = TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed)
    assets = load_track_assets(track)
    geom = TrackGeometry(*assets.centerline_widths.T)
    tex, orig = pov.build_texture(geom.xs, geom.ys, geom.w_left, geom.w_right, seed=seed)
    cam = pov.PovCamera(tex, orig, width=cfg.image_width, height=cfg.image_height, supersample=cfg.camera_supersample)
    rng = np.random.default_rng(seed)

    # Precompute curvature weights along centerline so corners get extra coverage.
    n_grid = 512
    s_grid = np.linspace(0.0, geom.length_m, n_grid, endpoint=False)
    curv = np.empty(n_grid, dtype=np.float64)
    for i, s in enumerate(s_grid):
        h0 = geom.point_at(float(s) - 1.5)[2]
        h1 = geom.point_at(float(s) + 1.5)[2]
        curv[i] = abs(math.remainder(h1 - h0, math.tau)) / 3.0
    weights = 1.0 + 18.0 * curv
    weights /= weights.sum()

    frames: list[np.ndarray] = []
    speeds: list[float] = []
    actions: list[tuple[float, float]] = []

    # 1. Perturbed off-center / off-heading poses (50% uniform, 50% curvature-weighted).
    n_unif = samples // 2
    n_curv = samples - n_unif
    s_unif = rng.uniform(0.0, geom.length_m, n_unif)
    s_curv_idx = rng.choice(n_grid, size=n_curv, p=weights)
    s_curv = (s_grid[s_curv_idx] + rng.uniform(0.0, geom.length_m / n_grid, n_curv)) % geom.length_m
    all_s = np.concatenate((s_unif, s_curv))

    for s in all_s:
        right, left = geom.width_at(float(s))
        # Mix tight centerline perturbations and wider recovery perturbations.
        if rng.random() < 0.65:
            offset = float(np.clip(rng.normal(0.0, 0.30), -0.72 * right, 0.72 * left))
            yaw_noise = float(rng.uniform(-0.22, 0.22))
        else:
            offset = float(rng.uniform(-0.75 * right, 0.75 * left))
            yaw_noise = float(rng.uniform(-0.36, 0.36))
        x, y, heading = geom.point_at(float(s), offset)
        yaw = heading + yaw_noise
        spd = float(rng.uniform(0.5, max_speed + 0.2))
        act = fast_map_teacher(geom, x, y, yaw, spd, max_speed=max_speed, lateral_accel=lateral_accel, braking=braking)
        frames.append(resize_frames(cam.render(x, y, yaw)))
        speeds.append(spd)
        actions.append(act)

    # 2. Closed-loop rollout lap.
    interval = cfg.control_interval_steps()
    env = make_env(assets, cfg)
    rollout_frames = 0
    try:
        obs, _ = env.reset(seed=seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        for tick in range(int(140 * cfg.control_hz)):
            x, y, yaw, spd = (float(obs[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            act = fast_map_teacher(geom, x, y, yaw, spd, max_speed=max_speed, lateral_accel=lateral_accel, braking=braking)
            if tick % 2 == 0:
                frames.append(resize_frames(cam.render(x, y, yaw)))
                speeds.append(spd)
                actions.append(act)
                rollout_frames += 1
            done = False
            for _ in range(interval):
                obs, _, term, trunc, _ = env.step(np.array([act]))
                if term or trunc or obs["collisions"][0] or obs["lap_counts"][0] > 0:
                    done = True
                    break
            if done:
                break
    finally:
        env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        frames=np.asarray(frames, dtype=np.uint8),
        speeds=np.asarray(speeds, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        track=track,
        seed=seed,
    )
    return {"path": str(out_path), "track": track, "seed": seed, "frames": len(frames), "rollout": rollout_frames}


class DrivingNet(nn.Module):
    def __init__(self, *, pretrained: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.maxpool = base.conv1, base.bn1, base.maxpool
        self.layer1, self.layer2, self.layer3 = base.layer1, base.layer2, base.layer3
        self.proj_conv = nn.Conv2d(256, PROJ_CHANNELS, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(PROJ_CHANNELS)
        self.head = nn.Sequential(
            nn.Linear(FEATURES, HIDDEN1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN1, HIDDEN2),
            nn.ReLU(),
            nn.Linear(HIDDEN2, 2),
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, frames: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        x = (frames.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        x = self.maxpool(self.bn1(self.conv1(x)).relu())
        x = self.layer3(self.layer2(self.layer1(x)))
        x = self.proj_bn(self.proj_conv(x)).relu()
        x = x.permute(0, 2, 3, 1).reshape(len(x), -1)
        s_norm = (speeds / SPEED_SCALE).unsqueeze(1)
        return self.head(torch.cat((x, s_norm, s_norm * s_norm), dim=1))


def export_weights(model: DrivingNet, output: Path, speed_cap: float) -> Path:
    if not 0 < speed_cap <= SPEED_SCALE:
        raise ValueError(f"speed cap must be in (0, {SPEED_SCALE}]")
    arrays: dict[str, np.ndarray] = {"format": np.array(FORMAT), "speed_cap": np.float32(speed_cap)}

    def fold(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
        fused = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
        kernel = fused.weight.detach().cpu().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().numpy().astype(np.float32)
        arrays[f"{name}.bias"] = fused.bias.detach().cpu().numpy().astype(np.float32)

    model.eval()
    fold("conv1", model.conv1, model.bn1)
    for name, _, _, stride in BLOCKS:
        block = model.get_submodule(name)
        fold(f"{name}.conv1", block.conv1, block.bn1)
        fold(f"{name}.conv2", block.conv2, block.bn2)
        if stride == 2:
            fold(f"{name}.downsample.0", *block.downsample)
    fold("proj", model.proj_conv, model.proj_bn)
    # Note: head indices in Sequential are 0 (Linear), 1 (ReLU), 2 (Dropout), 3 (Linear), 4 (ReLU), 5 (Linear)
    # Map them to weight names head.0, head.2, head.4 to match vision_resnet_policy.py
    for src_idx, dst_idx in ((0, 0), (3, 2), (5, 4)):
        layer = model.head[src_idx]
        arrays[f"head.{dst_idx}.weight"] = layer.weight.detach().cpu().T.contiguous().numpy().astype(np.float32)
        arrays[f"head.{dst_idx}.bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    output.mkdir(parents=True, exist_ok=True)
    path = output / CHECKPOINT
    np.savez_compressed(path, **arrays)
    return path


def verify_export(model: DrivingNet, weights_path: Path) -> float:
    model_cpu = model.cpu().eval()
    with np.load(weights_path, allow_pickle=False) as data:
        weights = {k: np.ascontiguousarray(data[k].astype(np.float32)) for k in data.files if k not in ("format", "speed_cap")}
    inf = _Inference()
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(5):
        frame = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
        spd = float(rng.uniform(0.5, 7.5))
        np_out = inf.predict(frame, spd, weights)
        resized = resize_frames(frame)[None]
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(resized), torch.tensor([spd], dtype=torch.float32))[0].numpy()
        max_diff = max(max_diff, float(np.max(np.abs(np_out - pt_out))))
    return max_diff


def load_shards(dirs: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames_l, speeds_l, actions_l = [], [], []
    for d in dirs:
        paths = sorted(d.glob("*.npz")) if d.is_dir() else [d]
        for p in paths:
            with np.load(p, allow_pickle=False) as data:
                frames_l.append(data["frames"])
                speeds_l.append(data["speeds"].astype(np.float32))
                act = data["actions"].astype(np.float32)
                act = act / np.array([STEER_SCALE, SPEED_SCALE], dtype=np.float32)
                actions_l.append(act)
    return np.concatenate(frames_l), np.concatenate(speeds_l), np.concatenate(actions_l)


def augment_batch(image: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # image: uint8 (B, H, W, 3) on GPU; target: float32 (B, 2) on GPU
    B = image.shape[0]
    device = image.device
    flip = torch.rand(B, device=device) < 0.5
    image = torch.where(flip[:, None, None, None], image.flip(2), image)
    target = target.clone()
    target[:, 0] *= torch.where(flip, -1.0, 1.0)

    # Photometric jitter in float [0, 255]
    img_f = image.float()
    # Brightness/contrast + slight per-channel gain
    gain = 1.0 + (torch.rand(B, 1, 1, 3, device=device) - 0.5) * 0.24
    bias = (torch.rand(B, 1, 1, 1, device=device) - 0.5) * 26.0
    noise = torch.randn_like(img_f) * 2.5
    img_f = (img_f * gain + bias + noise).clamp_(0.0, 255.0)
    return img_f, target


def fit_model(args) -> None:
    started = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    frames_np, speeds_np, targets_np = load_shards(args.data)
    n_total = len(frames_np)
    # Optional validation split from separate dir or 5% random holdout of fit tracks
    if args.val_data:
        v_frames_np, v_speeds_np, v_targets_np = load_shards(args.val_data)
        tr_frames = torch.from_numpy(frames_np)
        tr_speeds = torch.from_numpy(speeds_np)
        tr_targets = torch.from_numpy(targets_np)
        va_frames = torch.from_numpy(v_frames_np)
        va_speeds = torch.from_numpy(v_speeds_np)
        va_targets = torch.from_numpy(v_targets_np)
    else:
        perm = np.random.default_rng(args.seed).permutation(n_total)
        n_val = max(1, int(0.05 * n_total))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        tr_frames = torch.from_numpy(frames_np[tr_idx])
        tr_speeds = torch.from_numpy(speeds_np[tr_idx])
        tr_targets = torch.from_numpy(targets_np[tr_idx])
        va_frames = torch.from_numpy(frames_np[val_idx])
        va_speeds = torch.from_numpy(speeds_np[val_idx])
        va_targets = torch.from_numpy(targets_np[val_idx])

    model = DrivingNet(pretrained=args.init is None, dropout=args.dropout).to(device)
    if args.init is not None:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))

    print(
        json.dumps({
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "train_samples": len(tr_frames),
            "val_samples": len(va_frames),
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        }),
        flush=True,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def eval_val() -> tuple[float, float, float]:
        model.eval()
        tot_loss = tot_steer = tot_spd = 0.0
        with torch.no_grad():
            for i in range(0, len(va_frames), args.batch_size * 2):
                img = va_frames[i:i + args.batch_size * 2].to(device, non_blocking=True)
                spd = va_speeds[i:i + args.batch_size * 2].to(device, non_blocking=True)
                tgt = va_targets[i:i + args.batch_size * 2].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(img, spd)
                    ls = nn.functional.smooth_l1_loss(pred[:, 0], tgt[:, 0], beta=0.05)
                    lv = nn.functional.smooth_l1_loss(pred[:, 1], tgt[:, 1], beta=0.05)
                    loss = 3.0 * ls + lv
                n = len(img)
                tot_loss += float(loss) * n
                tot_steer += float((pred[:, 0] - tgt[:, 0]).abs().sum())
                tot_spd += float((pred[:, 1] - tgt[:, 1]).abs().sum())
        n = len(va_frames)
        return tot_loss / n, (tot_steer / n) * STEER_SCALE, (tot_spd / n) * SPEED_SCALE

    best_val = float("inf")
    best_state = None

    stages = []
    if args.warmup_epochs > 0:
        stages.append(("warmup", args.warmup_epochs))
    if args.finetune_epochs > 0:
        stages.append(("finetune", args.finetune_epochs))

    for stage_name, epochs in stages:
        if stage_name == "warmup":
            model.requires_grad_(False)
            for m in (model.proj_conv, model.proj_bn, model.head):
                m.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=1e-3,
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)
        else:
            model.requires_grad_(True)
            head_params = list(model.proj_conv.parameters()) + list(model.proj_bn.parameters()) + list(model.head.parameters())
            head_ids = {id(p) for p in head_params}
            backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": args.backbone_lr},
                    {"params": head_params, "lr": args.head_lr},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        for epoch in range(1, epochs + 1):
            if stage_name == "warmup":
                model.eval()
                model.proj_conv.train()
                model.proj_bn.train()
                model.head.train()
            else:
                model.train()

            tot = 0.0
            perm = torch.randperm(len(tr_frames))
            for idx in perm.split(args.batch_size):
                img = tr_frames[idx].to(device, non_blocking=True)
                spd = tr_speeds[idx].to(device, non_blocking=True)
                tgt = tr_targets[idx].to(device, non_blocking=True)
                img_aug, tgt_aug = augment_batch(img, tgt)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(img_aug, spd)
                    ls = nn.functional.smooth_l1_loss(pred[:, 0], tgt_aug[:, 0], beta=0.05)
                    lv = nn.functional.smooth_l1_loss(pred[:, 1], tgt_aug[:, 1], beta=0.05)
                    loss = 3.0 * ls + lv
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                tot += float(loss.detach()) * len(idx)
            scheduler.step()
            val_loss, steer_mae, spd_mae = eval_val()
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                print(
                    json.dumps({
                        "stage": stage_name,
                        "epoch": epoch,
                        "train_loss": round(tot / len(tr_frames), 5),
                        "val_loss": round(val_loss, 5),
                        "val_steer_mae_rad": round(steer_mae, 4),
                        "val_speed_mae_mps": round(spd_mae, 4),
                        "elapsed_s": round(perf_counter() - started, 1),
                    }),
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), args.checkpoint)
    weights_path = export_weights(model, args.weights_dir, args.speed_cap)
    max_diff = verify_export(model, weights_path)
    print(
        json.dumps({
            "checkpoint": str(args.checkpoint),
            "weights": str(weights_path),
            "weights_mb": round(weights_path.stat().st_size / 1e6, 2),
            "export_max_abs_diff": round(max_diff, 6),
            "best_val_loss": round(best_val, 5),
            "total_seconds": round(perf_counter() - started, 1),
        }),
        flush=True,
    )


def _dagger_one_rollout(job: dict) -> dict:
    from simulation.grand_prix import pov
    from simulation.grand_prix.policy import Observation
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import (
        TimeTrialConfig,
        load_track_assets,
        make_env,
        start_pose_from_centerline,
    )
    from .vision_resnet_policy import Driver as VisionResNetDriver

    track = job["track"]
    seed = int(job["seed"])
    max_speed = float(job["max_speed"])
    lateral_accel = float(job["lateral_accel"])
    braking = float(job["braking"])
    weights_dir = Path(job["weights_dir"])
    out_path = Path(job["output"])

    drv = VisionResNetDriver()
    drv.load(weights_dir)

    cfg = TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed)
    assets = load_track_assets(track)
    geom = TrackGeometry(*assets.centerline_widths.T)
    tex, orig = pov.build_texture(geom.xs, geom.ys, geom.w_left, geom.w_right, seed=seed)
    cam = pov.PovCamera(tex, orig, width=cfg.image_width, height=cfg.image_height, supersample=cfg.camera_supersample)
    interval = cfg.control_interval_steps()

    frames: list[np.ndarray] = []
    speeds: list[float] = []
    actions: list[tuple[float, float]] = []

    env = make_env(assets, cfg)
    completed = False
    try:
        obs, _ = env.reset(seed=seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        for tick in range(int(140 * cfg.control_hz)):
            x, y, yaw, spd = (float(obs[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            frame = cam.render(x, y, yaw)
            student_act = drv.drive(Observation(frame, spd, tick, "practice"))
            teacher_act = fast_map_teacher(
                geom, x, y, yaw, spd, max_speed=max_speed, lateral_accel=lateral_accel, braking=braking,
            )
            frames.append(resize_frames(frame))
            speeds.append(spd)
            actions.append(teacher_act)
            control = np.array([[student_act.steering_rad, min(student_act.target_speed_mps, 8.0)]])
            done = False
            for _ in range(interval):
                obs, _, term, trunc, _ = env.step(control)
                if obs["collisions"][0]:
                    done = True
                    break
                if obs["lap_counts"][0] > 0:
                    completed = True
                    done = True
                    break
                if term or trunc:
                    done = True
                    break
            if done:
                break
    finally:
        env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        frames=np.asarray(frames, dtype=np.uint8),
        speeds=np.asarray(speeds, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        track=track,
        seed=seed,
    )
    return {"path": str(out_path), "track": track, "seed": seed, "frames": len(frames), "completed": completed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--tracks", nargs="+", default=list(FIT_TRACKS), choices=FIT_TRACKS)
    gen.add_argument("--first-seed", type=int, default=0)
    gen.add_argument("--num-seeds", type=int, default=16)
    gen.add_argument("--samples-per-shard", type=int, default=1800)
    gen.add_argument("--max-speed", type=float, default=7.4)
    gen.add_argument("--lateral-accel", type=float, default=4.0)
    gen.add_argument("--braking", type=float, default=5.4)
    gen.add_argument("--jobs", type=int, default=4)

    tr = sub.add_parser("fit")
    tr.add_argument("--data", type=Path, action="append", required=True)
    tr.add_argument("--val-data", type=Path, action="append")
    tr.add_argument("--checkpoint", type=Path, required=True)
    tr.add_argument("--weights-dir", type=Path, required=True)
    tr.add_argument("--init", type=Path)
    tr.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    tr.add_argument("--warmup-epochs", type=int, default=5)
    tr.add_argument("--finetune-epochs", type=int, default=35)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--backbone-lr", type=float, default=2e-4)
    tr.add_argument("--head-lr", type=float, default=6e-4)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--speed-cap", type=float, default=7.4)
    tr.add_argument("--seed", type=int, default=42)

    dag = sub.add_parser("dagger")
    dag.add_argument("--weights-dir", type=Path, required=True)
    dag.add_argument("--output", type=Path, required=True)
    dag.add_argument("--tracks", nargs="+", default=list(FIT_TRACKS), choices=FIT_TRACKS)
    dag.add_argument("--first-seed", type=int, default=0)
    dag.add_argument("--num-seeds", type=int, default=8)
    dag.add_argument("--max-speed", type=float, default=7.4)
    dag.add_argument("--lateral-accel", type=float, default=4.0)
    dag.add_argument("--braking", type=float, default=5.4)
    dag.add_argument("--jobs", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "generate":
        if args.first_seed + args.num_seeds > 99:
            parser.error("Training seeds must stay strictly < 100")
        jobs = [
            {
                "track": track,
                "seed": seed,
                "samples": args.samples_per_shard,
                "max_speed": args.max_speed,
                "lateral_accel": args.lateral_accel,
                "braking": args.braking,
                "output": str(args.output / f"{track}-s{seed:02d}.npz"),
            }
            for track in args.tracks
            for seed in range(args.first_seed, args.first_seed + args.num_seeds)
        ]
        t0 = perf_counter()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(_generate_one_shard, jobs))
        total = sum(r["frames"] for r in rows)
        print(json.dumps({"shards": len(rows), "total_frames": total, "seconds": round(perf_counter() - t0, 1)}))
    elif args.cmd == "dagger":
        if args.first_seed + args.num_seeds > 99:
            parser.error("DAgger seeds must stay strictly < 100")
        jobs = [
            {
                "track": track,
                "seed": seed,
                "max_speed": args.max_speed,
                "lateral_accel": args.lateral_accel,
                "braking": args.braking,
                "weights_dir": str(args.weights_dir),
                "output": str(args.output / f"dagger-{track}-s{seed:02d}.npz"),
            }
            for track in args.tracks
            for seed in range(args.first_seed, args.first_seed + args.num_seeds)
        ]
        t0 = perf_counter()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(_dagger_one_rollout, jobs))
        print(json.dumps({"rollouts": len(rows), "completed": sum(r["completed"] for r in rows),
                          "total_frames": sum(r["frames"] for r in rows), "seconds": round(perf_counter() - t0, 1)}))
    else:
        fit_model(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
