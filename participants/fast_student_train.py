"""Big vision teacher training (ConvNeXt-Small / ResNet-50) and distillation into FastStudentNet."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ResNet50_Weights,
    convnext_small,
    resnet50,
)

from .fast_student_policy import (
    ARCH_PRESETS,
    CHECKPOINT,
    FORMAT,
    StudentArch,
    _StudentInference,
    resize_frames_hw,
)
from .vision_resnet_policy import ControllerConfig, MEAN, SPEED_SCALE, STD, STEER_SCALE


class _BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.downsample(x) if self.downsample is not None else x
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + skip, inplace=True)


class FastStudentNet(nn.Module):
    def __init__(self, arch: StudentArch, *, dropout: float = 0.05) -> None:
        super().__init__()
        self.arch = arch
        self.conv1 = nn.Conv2d(3, arch.stem_c, arch.stem_k, stride=2, padding=arch.stem_k // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(arch.stem_c)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1) if arch.use_pool else None

        self.block_names: list[str] = []
        self.blocks = nn.ModuleList()
        for name, in_c, out_c, stride in arch.blocks:
            self.block_names.append(name)
            self.blocks.append(_BasicBlock(in_c, out_c, stride))

        last_c = arch.blocks[-1][2]
        self.proj_conv = nn.Conv2d(last_c, arch.proj_c, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(arch.proj_c)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, arch.height, arch.width)
            sp = self._forward_spatial(dummy)
            self.spatial_h, self.spatial_w = int(sp.shape[2]), int(sp.shape[3])
            feat_dim = int(sp.numel()) + 2

        self.head = nn.Sequential(
            nn.Linear(feat_dim, arch.hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(arch.hidden1, arch.hidden2),
            nn.ReLU(),
            nn.Linear(arch.hidden2, 2),
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def _forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.maxpool is not None:
            x = self.maxpool(x)
        for blk in self.blocks:
            x = blk(x)
        return F.relu(self.proj_bn(self.proj_conv(x)), inplace=True)

    def forward_with_feat(self, frames: torch.Tensor, speeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (frames.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        sp = self._forward_spatial(x)
        flat = sp.permute(0, 2, 3, 1).reshape(len(x), -1)
        s_norm = (speeds / SPEED_SCALE).unsqueeze(1)
        out = self.head(torch.cat((flat, s_norm, s_norm * s_norm), dim=1))
        return out, sp

    def forward(self, frames: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        return self.forward_with_feat(frames, speeds)[0]


class BigTeacherNet(nn.Module):
    """High-capacity pretrained vision teacher operating on 128x192 frames."""

    def __init__(self, backbone: str = "convnext_small", *, pretrained: bool = True, dropout: float = 0.15) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "convnext_small":
            base = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = base.features
            in_c = 768
        elif backbone == "resnet50":
            base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            in_c = 2048
        else:
            raise ValueError(f"Unsupported teacher backbone: {backbone}")

        self.proj = nn.Sequential(
            nn.Conv2d(in_c, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        # 128x192 -> 4x6 spatial grid -> 4*6*128 + 2 = 3074
        self.head = nn.Sequential(
            nn.Linear(4 * 6 * 128 + 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward_with_feat(self, frames: torch.Tensor, speeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (frames.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        sp = self.proj(self.features(x))
        flat = sp.permute(0, 2, 3, 1).reshape(len(x), -1)
        s_norm = (speeds / SPEED_SCALE).unsqueeze(1)
        out = self.head(torch.cat((flat, s_norm, s_norm * s_norm), dim=1))
        return out, sp

    def forward(self, frames: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        return self.forward_with_feat(frames, speeds)[0]


def export_student_weights(
    model: FastStudentNet,
    output_dir: Path,
    speed_cap: float = SPEED_SCALE,
    controller: ControllerConfig | None = None,
) -> Path:
    if not 0 < speed_cap <= SPEED_SCALE:
        raise ValueError(f"speed cap must be in (0, {SPEED_SCALE}]")
    arrays: dict[str, np.ndarray] = {
        "format": np.array(FORMAT),
        "arch_json": np.array(model.arch.to_json()),
        "speed_cap": np.float32(speed_cap),
    }
    if controller is not None:
        arrays["controller_json"] = np.array(json.dumps(asdict(controller)))

    def fold(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
        fused = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
        kernel = fused.weight.detach().cpu().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().numpy().astype(np.float32)
        arrays[f"{name}.bias"] = fused.bias.detach().cpu().numpy().astype(np.float32)

    model.eval()
    fold("conv1", model.conv1, model.bn1)
    for name, blk in zip(model.block_names, model.blocks):
        fold(f"{name}.conv1", blk.conv1, blk.bn1)
        fold(f"{name}.conv2", blk.conv2, blk.bn2)
        if blk.downsample is not None:
            fold(f"{name}.downsample.0", blk.downsample[0], blk.downsample[1])
    fold("proj", model.proj_conv, model.proj_bn)
    for src_idx, dst_idx in ((0, 0), (3, 2), (5, 4)):
        layer = model.head[src_idx]
        arrays[f"head.{dst_idx}.weight"] = layer.weight.detach().cpu().T.contiguous().numpy().astype(np.float32)
        arrays[f"head.{dst_idx}.bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / CHECKPOINT
    np.savez_compressed(path, **arrays)
    return path


def verify_student_export(model: FastStudentNet, weights_path: Path) -> float:
    model_cpu = model.cpu().eval()
    with np.load(weights_path, allow_pickle=False) as data:
        meta_keys = {"format", "arch_json", "speed_cap", "controller_json"}
        weights = {k: np.ascontiguousarray(data[k].astype(np.float32)) for k in data.files if k not in meta_keys}
    inf = _StudentInference(model.arch)
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(5):
        frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        spd = float(rng.uniform(0.5, 7.5))
        np_out = inf.predict(frame, spd, weights)
        resized = resize_frames_hw(frame, model.arch.height, model.arch.width)[None]
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(resized), torch.tensor([spd], dtype=torch.float32))[0].numpy()
        max_diff = max(max_diff, float(np.max(np.abs(np_out - pt_out))))
    return max_diff
