"""MobileNetV3-small camera policy with local, CPU-only inference."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import adaptive_avg_pool2d, interpolate
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from simulation.grand_prix.policy import Observation

from .rookie_policy import Driver as RookieDriver, VISION_CHECKPOINT_NAME


CHECKPOINT_FORMAT = "garage-vision-v1"
IMAGE_SIZE = (96, 128)
STEERING_LIMIT = 0.4
SPEED_MIN, SPEED_MAX = 1.0, 5.4


def resize(frames: torch.Tensor) -> torch.Tensor:
    return interpolate(frames.permute(0, 3, 1, 2).float(), size=IMAGE_SIZE, mode="bilinear",
                       align_corners=False, antialias=True).round().to(torch.uint8)


class VisionPolicy(nn.Module):
    def __init__(self, *, pretrained: bool = False):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.backbone = backbone.features
        self.head = nn.Sequential(nn.Linear(577, 128), nn.Hardswish(), nn.Linear(128, 2))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, frames: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        x = (frames.float() / 255 - self.mean) / self.std
        x = self.backbone(x)
        x = torch.cat((adaptive_avg_pool2d(x, 1).flatten(1), speeds.reshape(-1, 1) / 8), dim=1)
        return self.head(x)


class Driver(RookieDriver):
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a directory containing {VISION_CHECKPOINT_NAME}")
        torch.set_num_threads(1)
        checkpoint = torch.load(weights_dir / VISION_CHECKPOINT_NAME, map_location="cpu", weights_only=True)
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise ValueError(f"Expected {CHECKPOINT_FORMAT} checkpoint")
        self.policy = VisionPolicy()
        self.policy.load_state_dict(checkpoint["state_dict"])
        self.policy.eval()
        with torch.inference_mode():
            self.policy(torch.zeros((1, 3, *IMAGE_SIZE), dtype=torch.uint8), torch.zeros(1))

    @torch.inference_mode()
    def predict(self, observation: Observation) -> tuple[float, float]:
        frame = torch.from_numpy(np.array(observation.frame, copy=True)).unsqueeze(0)
        speed = torch.tensor([observation.speed_mps], dtype=torch.float32)
        steering, target = self.policy(resize(frame), speed)[0].tolist()
        return (
            float(np.clip(steering, -1, 1)) * STEERING_LIMIT,
            float(np.clip(target, 0, 1)) * (SPEED_MAX - SPEED_MIN) + SPEED_MIN,
        )
