"""PyTorch training and NumPy weight export for the bird's-eye view (BEV) driving policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .bev_policy import (
    BEV_H,
    BEV_W,
    CHECKPOINT,
    CONV_CHANNELS,
    FEATURES,
    FORMAT,
    HIDDEN1,
    HIDDEN2,
    MEAN,
    MODES,
    PROJ_CHANNELS,
    SEG_CLASSES,
    SEG_HIDDEN,
    SPEED_SCALE,
    STD,
    STEER_SCALE,
    _Inference,
    bev_projection,
    input_channels_for_mode,
)


def heuristic_bev_mask_torch(rgb_01: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """PyTorch equivalent of bev_policy.heuristic_bev_mask on NCHW [0, 1] BEV RGB."""
    r, g, b = rgb_01[:, 0], rgb_01[:, 1], rgb_01[:, 2]
    cmax = torch.maximum(torch.maximum(r, g), b)
    cmin = torch.minimum(torch.minimum(r, g), b)
    sat = (cmax - cmin) / torch.clamp(cmax, min=1e-4)
    lum = (r + g + b) * (1.0 / 3.0)
    road = (
        torch.clamp((0.24 - sat) * 8.0, 0.0, 1.0)
        * torch.clamp((0.62 - lum) * 8.0, 0.0, 1.0)
        * torch.clamp((lum - 0.10) * 10.0, 0.0, 1.0)
    )
    kerb = torch.clamp((lum - 0.56) * 8.0, 0.0, 1.0) * torch.clamp((0.32 - sat) * 6.0, 0.0, 1.0)
    grass = torch.clamp(1.0 - torch.maximum(road, kerb), 0.0, 1.0)
    return torch.stack((grass, road, kerb), dim=1) * valid


class BevDrivingNet(nn.Module):
    def __init__(self, mode: str = "rgb", *, aux_mask: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported BEV mode: {mode}")
        self.mode = mode
        self.aux_mask = aux_mask
        c_in = input_channels_for_mode(mode)

        if mode in ("learned_mask", "pure_mask"):
            self.seg1 = nn.Conv2d(3, SEG_HIDDEN, kernel_size=3, padding=1, bias=False)
            self.seg_bn1 = nn.BatchNorm2d(SEG_HIDDEN)
            self.seg2 = nn.Conv2d(SEG_HIDDEN, SEG_CLASSES, kernel_size=3, padding=1, bias=True)
        else:
            self.seg1 = self.seg_bn1 = self.seg2 = None

        c1, c2, c3, c4 = CONV_CHANNELS
        self.conv1 = nn.Conv2d(c_in, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c3)
        self.conv4 = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(c4)
        self.proj = nn.Conv2d(c4, PROJ_CHANNELS, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(PROJ_CHANNELS)

        self.head = nn.Sequential(
            nn.Linear(FEATURES, HIDDEN1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN1, HIDDEN2),
            nn.ReLU(),
            nn.Linear(HIDDEN2, 2),
        )

        if aux_mask and mode not in ("learned_mask", "pure_mask"):
            self.aux_dec = nn.Sequential(
                nn.Conv2d(c1 + c2, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, SEG_CLASSES, kernel_size=1),
            )
        else:
            self.aux_dec = None

        _, valid = bev_projection(240, 320)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("valid", torch.tensor(valid).view(1, 1, BEV_H, BEV_W), persistent=False)

    def forward(
        self, bev_frames: torch.Tensor, speeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass on uint8 or float [0..255] NHWC BEV frames (B, BEV_H, BEV_W, 3)."""
        rgb_01 = bev_frames.permute(0, 3, 1, 2).float() / 255.0
        rgb_norm = ((rgb_01 - self.mean) / self.std) * self.valid

        seg_logits = None
        if self.mode == "rgb":
            x_in = rgb_norm
        elif self.mode == "mask_input":
            mask = heuristic_bev_mask_torch(rgb_01, self.valid)
            x_in = torch.cat((rgb_norm, mask), dim=1)
        else:
            s1 = F.relu(self.seg_bn1(self.seg1(rgb_norm)))
            seg_logits = self.seg2(s1)
            probs = F.softmax(seg_logits, dim=1) * self.valid
            x_in = torch.cat((rgb_norm, probs), dim=1) if self.mode == "learned_mask" else probs

        f1 = F.relu(self.bn1(self.conv1(x_in)))
        f2 = F.relu(self.bn2(self.conv2(f1)))
        skip = F.relu(self.bn3(self.conv3(f2)))
        y = F.relu(self.bn4(self.conv4(skip)) + skip)
        proj = F.relu(self.proj_bn(self.proj(y)))
        flat = proj.permute(0, 2, 3, 1).reshape(len(proj), -1)
        s_norm = (speeds / SPEED_SCALE).unsqueeze(1)
        action = self.head(torch.cat((flat, s_norm, s_norm * s_norm), dim=1))

        if self.aux_dec is not None:
            up2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
            aux_half = self.aux_dec(torch.cat((f1, up2), dim=1))
            aux_logits = F.interpolate(aux_half, size=(BEV_H, BEV_W), mode="bilinear", align_corners=False)
            if seg_logits is None:
                seg_logits = aux_logits
        return action, seg_logits


def export_weights(model: BevDrivingNet, output: Path, speed_cap: float) -> Path:
    if not 0 < speed_cap <= SPEED_SCALE:
        raise ValueError(f"speed cap must be in (0, {SPEED_SCALE}]")
    arrays: dict[str, np.ndarray] = {
        "format": np.array(FORMAT),
        "mode": np.array(model.mode),
        "speed_cap": np.float32(speed_cap),
    }

    def fold_conv_bn(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
        fused = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
        kernel = fused.weight.detach().cpu().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().numpy().astype(np.float32)
        arrays[f"{name}.bias"] = fused.bias.detach().cpu().numpy().astype(np.float32)

    def dump_conv(name: str, conv: nn.Conv2d) -> None:
        kernel = conv.weight.detach().cpu().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().numpy().astype(np.float32)
        arrays[f"{name}.bias"] = conv.bias.detach().cpu().numpy().astype(np.float32)

    model.eval()
    if model.mode in ("learned_mask", "pure_mask"):
        fold_conv_bn("seg1", model.seg1, model.seg_bn1)
        dump_conv("seg2", model.seg2)
    fold_conv_bn("conv1", model.conv1, model.bn1)
    fold_conv_bn("conv2", model.conv2, model.bn2)
    fold_conv_bn("conv3", model.conv3, model.bn3)
    fold_conv_bn("conv4", model.conv4, model.bn4)
    fold_conv_bn("proj", model.proj, model.proj_bn)
    for src_idx, dst_idx in ((0, 0), (3, 2), (5, 4)):
        linear = model.head[src_idx]
        arrays[f"head.{dst_idx}.weight"] = linear.weight.detach().cpu().T.contiguous().numpy().astype(np.float32)
        arrays[f"head.{dst_idx}.bias"] = linear.bias.detach().cpu().numpy().astype(np.float32)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    return output


def verify_export_parity(model: BevDrivingNet, weights_path: Path, tol: float = 1e-4) -> float:
    """Verify NumPy _Inference matches PyTorch BevDrivingNet (FP32 CPU) on random 320x240 frames."""
    from .bev_policy import project_to_bev

    model_cpu = model.eval().to("cpu")
    with np.load(weights_path, allow_pickle=False) as data:
        weights = {k: data[k].astype(np.float32, copy=False) for k in data.files if k not in ("format", "mode", "speed_cap")}
    inf = _Inference(model_cpu.mode)
    rng = np.random.default_rng(123)
    max_err = 0.0
    for _ in range(5):
        frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        speed = float(rng.uniform(0.5, 7.5))
        np_out = inf.predict(frame, speed, weights).copy()
        bev = project_to_bev(frame)
        with torch.no_grad():
            pt_out, _ = model_cpu(
                torch.from_numpy(bev[None]),
                torch.tensor([speed], dtype=torch.float32),
            )
        err = float(np.max(np.abs(np_out - pt_out.numpy()[0])))
        max_err = max(max_err, err)
    if max_err > tol:
        raise AssertionError(f"NumPy vs PyTorch parity mismatch: {max_err:.6f} > {tol}")
    return max_err


def _augment_batch(
    frames: torch.Tensor,
    actions: torch.Tensor,
    masks: torch.Tensor,
    has_mask: torch.Tensor,
    *,
    mirror_p: float = 0.5,
    color_jitter: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact horizontal mirror in BEV + photometric jitter."""
    frames = frames.float()
    actions = actions.clone()
    masks = masks.clone()
    b = frames.shape[0]
    device = frames.device

    if mirror_p > 0.0:
        flip = torch.rand(b, device=device) < mirror_p
        if flip.any():
            frames[flip] = torch.flip(frames[flip], dims=[2])
            actions[flip, 0] = -actions[flip, 0]
            masks[flip] = torch.flip(masks[flip], dims=[2])

    if color_jitter:
        # Random brightness, contrast, per-channel gain & small additive noise (domain generalization).
        gain = torch.empty((b, 1, 1, 3), device=device).uniform_(0.78, 1.22)
        bias = torch.empty((b, 1, 1, 3), device=device).uniform_(-18.0, 18.0)
        global_scale = torch.empty((b, 1, 1, 1), device=device).uniform_(0.85, 1.15)
        frames = torch.clamp(frames * (gain * global_scale) + bias, 0.0, 255.0)
    return frames, actions, masks


def train_model(
    train_npz: Path,
    val_npz: Path,
    out_dir: Path,
    *,
    mode: str = "rgb",
    aux_mask: bool = False,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seg_weight: float = 0.25,
    speed_cap: float = 8.0,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = dict(np.load(train_npz, allow_pickle=False))
    va = dict(np.load(val_npz, allow_pickle=False))

    tr_frames = torch.from_numpy(tr["bev_frames"])
    tr_speeds = torch.from_numpy(tr["speeds"].astype(np.float32))
    tr_actions = torch.from_numpy(tr["actions"].astype(np.float32))
    tr_masks = torch.from_numpy(tr["bev_masks"].astype(np.int64))
    tr_has_mask = torch.from_numpy(tr["has_mask"].astype(np.bool_))
    tr_weights = torch.from_numpy(tr["sample_weights"].astype(np.float32))

    va_frames = torch.from_numpy(va["bev_frames"])
    va_speeds = torch.from_numpy(va["speeds"].astype(np.float32))
    va_actions = torch.from_numpy(va["actions"].astype(np.float32))
    va_masks = torch.from_numpy(va["bev_masks"].astype(np.int64))
    va_has_mask = torch.from_numpy(va["has_mask"].astype(np.bool_))

    use_seg = aux_mask or mode in ("learned_mask", "pure_mask")
    model = BevDrivingNet(mode=mode, aux_mask=aux_mask).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    class_weights = torch.tensor([1.0, 1.0, 2.5], dtype=torch.float32, device=device)
    valid_bool = (model.valid[0, 0] > 0.5)  # (BEV_H, BEV_W)

    n_train = len(tr_frames)
    n_val = len(va_frames)
    best_val = float("inf")
    best_state = None
    best_metrics = {}
    t0 = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        tr_ctrl_sum, tr_seg_sum, n_batches = 0.0, 0.0, 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            f = tr_frames[idx].to(device, non_blocking=True)
            s = tr_speeds[idx].to(device, non_blocking=True)
            a = tr_actions[idx].to(device, non_blocking=True)
            m = tr_masks[idx].to(device, non_blocking=True)
            hm = tr_has_mask[idx].to(device, non_blocking=True)
            w = tr_weights[idx].to(device, non_blocking=True)

            f, a, m = _augment_batch(f, a, m, hm)
            target_steer = torch.clamp(a[:, 0] / STEER_SCALE, -1.0, 1.0)
            target_speed = torch.clamp(a[:, 1] / SPEED_SCALE, 0.0, 1.0)

            pred, seg_logits = model(f, s)
            loss_steer = F.smooth_l1_loss(pred[:, 0], target_steer, beta=0.1, reduction="none")
            loss_speed = F.smooth_l1_loss(pred[:, 1], target_speed, beta=0.1, reduction="none")
            ctrl_loss = ((2.0 * loss_steer + 1.0 * loss_speed) * w).mean()

            loss = ctrl_loss
            seg_loss_val = 0.0
            if use_seg and seg_logits is not None and hm.any():
                # Compute CE only on frames with GT masks and pixels inside camera FOV.
                sl = seg_logits[hm]
                tm = m[hm].clone()
                tm[:, ~valid_bool] = -100
                seg_loss = F.cross_entropy(sl, tm, weight=class_weights, ignore_index=-100)
                loss = loss + seg_weight * seg_loss
                seg_loss_val = float(seg_loss.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_ctrl_sum += float(ctrl_loss.item())
            tr_seg_sum += seg_loss_val
            n_batches += 1
        sched.step()

        model.eval()
        val_steer_err, val_speed_err, val_ctrl_loss = 0.0, 0.0, 0.0
        val_seg_correct, val_seg_total = 0, 0
        with torch.no_grad():
            for start in range(0, n_val, batch_size):
                f = va_frames[start : start + batch_size].to(device)
                s = va_speeds[start : start + batch_size].to(device)
                a = va_actions[start : start + batch_size].to(device)
                m = va_masks[start : start + batch_size].to(device)
                hm = va_has_mask[start : start + batch_size].to(device)

                target_steer = torch.clamp(a[:, 0] / STEER_SCALE, -1.0, 1.0)
                target_speed = torch.clamp(a[:, 1] / SPEED_SCALE, 0.0, 1.0)
                pred, seg_logits = model(f, s)
                ls = F.smooth_l1_loss(pred[:, 0], target_steer, beta=0.1, reduction="sum")
                lv = F.smooth_l1_loss(pred[:, 1], target_speed, beta=0.1, reduction="sum")
                val_ctrl_loss += float((2.0 * ls + lv).item())
                val_steer_err += float((pred[:, 0] - target_steer).abs().sum().item()) * STEER_SCALE
                val_speed_err += float((pred[:, 1] - target_speed).abs().sum().item()) * SPEED_SCALE
                if use_seg and seg_logits is not None and hm.any():
                    preds = seg_logits[hm].argmax(dim=1)
                    gt = m[hm]
                    mask_v = valid_bool.unsqueeze(0).expand_as(gt)
                    val_seg_correct += int((preds[mask_v] == gt[mask_v]).sum().item())
                    val_seg_total += int(mask_v.sum().item())

        val_ctrl_loss /= n_val
        val_steer_mae = val_steer_err / n_val
        val_speed_mae = val_speed_err / n_val
        val_seg_acc = (val_seg_correct / val_seg_total) if val_seg_total > 0 else None
        if val_ctrl_loss < best_val:
            best_val = val_ctrl_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "best_epoch": epoch,
                "val_ctrl_loss": round(val_ctrl_loss, 5),
                "val_steer_mae_rad": round(val_steer_mae, 5),
                "val_speed_mae_mps": round(val_speed_mae, 4),
                "val_seg_acc": round(val_seg_acc, 4) if val_seg_acc is not None else None,
            }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            seg_str = f" seg_acc={val_seg_acc:.3f}" if val_seg_acc is not None else ""
            print(
                f"[{mode}{'+aux' if aux_mask else ''}] ep {epoch:02d}/{epochs} "
                f"tr_ctrl={tr_ctrl_sum/n_batches:.4f} val_ctrl={val_ctrl_loss:.4f} "
                f"steer_mae={val_steer_mae:.4f}rad speed_mae={val_speed_mae:.3f}m/s{seg_str}",
                flush=True,
            )

    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = export_weights(model, out_dir / CHECKPOINT, speed_cap)
    parity_err = verify_export_parity(model, weights_path)
    summary = {
        "mode": mode,
        "aux_mask": aux_mask,
        "train_samples": n_train,
        "val_samples": n_val,
        "epochs": epochs,
        "train_s": round(perf_counter() - t0, 1),
        "weights_bytes": weights_path.stat().st_size,
        "parity_err": round(parity_err, 7),
        **best_metrics,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="rgb")
    parser.add_argument("--aux-mask", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seg-weight", type=float, default=0.25)
    parser.add_argument("--speed-cap", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_model(
        args.train,
        args.val,
        args.out,
        mode=args.mode,
        aux_mask=args.aux_mask,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seg_weight=args.seg_weight,
        speed_cap=args.speed_cap,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
