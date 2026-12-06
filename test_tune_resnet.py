from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tune_resnet import CHECKPOINT, search


class VettingCacheTest(unittest.TestCase):
    def test_search_records_checkpoint_digest_and_vetting_accepts_identical_weights(self):
        def evaluate(_pool, _weights, controllers, scenarios):
            return [[{"track": track, "cost": 100, "laps": 1, "track_limit_excursions": 0, "reason": "completed"}
                     for track, _ in scenarios] for _ in controllers]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            weights = root / "weights"
            weights.mkdir()
            (weights / CHECKPOINT).write_bytes(b"checkpoint")
            with (patch("tune_resnet.ProcessPoolExecutor"), patch("builtins.print"),
                  patch("tune_resnet.evaluate", side_effect=evaluate)):
                search(weights, output, 42, 1, 3, 1, 1)
            report = json.loads(output.read_text())
            self.assertEqual(report["checkpoint_sha256"], sha256(b"checkpoint").hexdigest())

            relocated = weights.rename(root / "relocated")
            with patch("tune_resnet.ProcessPoolExecutor"):
                search(relocated, output, 42, 1, 3, 1, 1, vet_only=True)

    def test_vetting_rejects_another_checkpoint_and_reports_without_a_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            (root / CHECKPOINT).write_bytes(b"replacement checkpoint")
            for report in ({}, {"checkpoint_sha256": sha256(b"original checkpoint").hexdigest()}):
                with self.subTest(report=report), patch("tune_resnet.ProcessPoolExecutor") as pool:
                    output.write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError, "missing or mismatched checkpoint digest"):
                        search(root, output, 42, 1, 3, 1, 1, vet_only=True)
                    pool.assert_not_called()
                    self.assertEqual(json.loads(output.read_text()), report)


if __name__ == "__main__":
    unittest.main()
