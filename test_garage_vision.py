import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from driver import Drive
from participants.garage_vision import CHECKPOINT_FORMAT, VisionPolicy
from participants.garage_rollouts import collect
from participants.garage_vision_train import load_rollout_data, load_training_data, validate_rollout_split
from participants.rookie_policy import CHECKPOINT_NAME, VISION_CHECKPOINT_NAME
from simulation.grand_prix.policy import Action, Observation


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

    def test_worker_prefers_vision_only_for_the_shared_rookie_release(self):
        for name in (CHECKPOINT_NAME, VISION_CHECKPOINT_NAME):
            (self.root / name).touch()
        with patch("participants.garage_vision.Driver") as vision:
            Drive().load(self.root)
            vision.return_value.load.assert_called_once_with(self.root)
        (self.root / "track.weights.npz").touch()
        with self.assertRaisesRegex(ValueError, "Supply only one starter checkpoint"):
            Drive().load(self.root)

    def test_rollout_records_reference_actions_and_training_undoes_the_speed_bonus(self):
        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 4.0, 0, "practice")

        def run_lap(drive, config, *, cutoff_s):
            self.assertEqual((config.map_name, config.seed, config.camera_seed), ("Spa", 17, 17))
            self.assertAlmostEqual(drive(observation).target_speed_mps, 3.9375)
            return {"valid": True}

        with (patch("participants.garage_rollouts.RookieDriver") as expert,
              patch("participants.garage_rollouts.run_lap", side_effect=run_lap)):
            expert.return_value.drive.return_value = Action(0.075, 3.9375)
            report = collect(("Spa", 17, self.root, None, self.root))

        frames, speeds, labels = load_rollout_data([Path(report["path"])], torch.device("cpu"))
        self.assertEqual(frames.shape, (1, 3, 96, 128))
        self.assertEqual(speeds.item(), 4.0)
        self.assertAlmostEqual(labels[0, 0].item(), 0.075 / 0.4)
        self.assertAlmostEqual(labels[0, 1].item(), (3.75 - 1.0) / 4.4)

    def test_rollout_loader_rejects_the_holdout_circuit_and_scoring_seed(self):
        path = self.root / "rollout.npz"
        for track, seed in (("Zandvoort", 17), ("Spa", 100)):
            with self.subTest(track=track, seed=seed):
                np.savez(path, track=track, seed=seed,
                         frames=np.zeros((1, 120, 160, 3), dtype=np.uint8),
                         speeds=np.ones(1, dtype=np.float32), actions=np.zeros((1, 2), dtype=np.float32))
                with self.assertRaisesRegex(ValueError, "training circuit and seed"):
                    load_rollout_data([path], torch.device("cpu"))

    def test_expert_and_mixed_rollouts_from_one_circuit_and_seed_stay_together(self):
        expert = self.root / "expert.npz"
        mixed = self.root / "mixed.npz"
        np.savez(expert, track="Spa", seed=17)
        np.savez(mixed, track="Spa", seed=17)
        with self.assertRaisesRegex(ValueError, "disjoint fit and validation rollout groups"):
            validate_rollout_split([expert], [mixed])

        np.savez(mixed, track="Spa", seed=31)
        validate_rollout_split([expert], [mixed])
