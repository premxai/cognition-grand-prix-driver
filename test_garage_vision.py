import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from driver import Drive
from participants.garage_vision import CHECKPOINT_FORMAT, VisionPolicy
from participants.garage_vision_train import load_training_data
from participants.rookie_policy import VISION_CHECKPOINT_NAME
from simulation.grand_prix.policy import Observation


class GarageVisionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        torch.set_num_threads(1)

    def test_worker_loads_local_vision_weights_and_keeps_speed_and_pit_rules(self):
        model = VisionPolicy()
        with torch.no_grad():
            model.head[-1].weight.zero_()
            model.head[-1].bias.copy_(torch.tensor([0.0, 1.0]))
        torch.save({"format": CHECKPOINT_FORMAT, "state_dict": model.state_dict()},
                   self.root / VISION_CHECKPOINT_NAME)
        driver = Drive()
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError("offline")):
            driver.load(self.root)
        for shape in ((240, 320, 3), (120, 160, 3)):
            observation = Observation(np.zeros(shape, dtype=np.uint8), 4.0, 0, "practice")
            with patch("participants.worker_policy.recommend_pit_action", return_value=(True, "medium")):
                action = driver.drive(observation)
            self.assertEqual(action.steering_rad, 0.0)
            self.assertAlmostEqual(action.target_speed_mps, 6.9)
            self.assertTrue(action.pit_request)
            self.assertEqual(action.pit_compound, "medium")

    def test_validation_uses_distinct_shards_from_train_and_not_the_holdout(self):
        (self.root / "shards").mkdir()
        train_shards = ["spa-reference.npz", "spa-recovery.npz"]
        (self.root / "manifest.json").write_text(json.dumps({
            "renderer": "godot",
            "shards": ([{"path": name, "map": "Spa", "frames": 1} for name in train_shards]
                       + [{"path": "holdout.npz", "map": "Zandvoort"}]),
            "split": {"train": {"shards": train_shards}, "test": {"shards": ["holdout.npz"]}},
        }))
        for name in train_shards:
            np.savez(self.root / "shards" / name, frames=np.zeros((1, 240, 320, 3), dtype=np.uint8),
                     speeds=np.ones(1), actions=np.array([[0, 3.0]]))
        _, train, validation, report = load_training_data(self.root, torch.device("cpu"))
        self.assertEqual({train.item(), validation.item()}, {0, 1})
        self.assertCountEqual(report["train"]["shards"] + report["validation"]["shards"], train_shards)
