import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from participants.garage_train import train, training_shards
from participants.rookie_policy import CHECKPOINT_NAME, Policy


class GarageTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "shards").mkdir()
        self.manifest = {
            "renderer": "godot",
            "shards": [
                {"path": "spa.npz", "map": "Spa", "frames": 2},
                {"path": "legacy.npz", "map": "Spielberg", "renderer": "numpy"},
                {"path": "holdout.npz", "map": "Zandvoort"},
            ],
            "split": {
                "train": {"shards": ["spa.npz", "legacy.npz"]},
                "test": {"shards": ["holdout.npz"]},
            },
        }

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def test_fits_and_saves_checkpoint_using_selected_godot_shards(self):
        self.write_manifest()
        np.savez(
            self.root / "shards" / "spa.npz",
            frames=np.full((2, 240, 320, 3), 80, dtype=np.uint8),
            speeds=np.array([1.0, 2.0]),
            actions=np.array([[0.0, 2.0], [0.0, 3.0]]),
        )
        weights = self.root / "weights"
        report = train(self.root, weights)
        self.assertEqual(report["training_examples"], 4)
        self.assertEqual([row["shard"] for row in report["shards"]], ["spa.npz"])
        self.assertTrue(np.isfinite(Policy.load(weights / CHECKPOINT_NAME).weights).all())

    def test_rejects_split_overlap(self):
        self.manifest["split"]["train"]["shards"].append("holdout.npz")
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "disjoint"):
            training_shards(self.root)

    def test_rejects_zandvoort_mislabeled_as_train(self):
        self.manifest["split"]["train"]["shards"].append("holdout.npz")
        self.manifest["split"]["test"]["shards"].clear()
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Zandvoort is held out"):
            training_shards(self.root)
