# Build your own driver for the public circuits

Download and verify the [current garage dataset](driving-dataset-card.md#download-and-verify).
Train on your own machine or on cloud compute you arrange. Teams bring
their own GPUs if their training needs them; the event does not provide
training compute. The CPU example below needs only this template and the
downloaded data. Use [portal practice](PRACTICE.md#portal-practice) to run
on an official public circuit; the starter does not include that simulator
or its maps.

Race 1 uses real circuit widths (roughly 12–15 m) in both the physics and
the 320×240 Godot onboard view. Use the current garage release rather
than mixing in old-width examples. Keep the manifest's test split out of
training and tuning.

## Train for Grand Prix v1

This small baseline uses the template's pooled-RGB NumPy model to learn
steering and target speed from map-reference and recovery labels. It uses
only the current frame; it does not learn traffic or pit strategy. A
successful fit and reload do not guarantee a clean lap.

From the template root, activate the Python environment in the
[README](README.md#start-here) and set `DATASET` to the extracted directory
containing `manifest.json` and `shards/`. Use a fresh output directory
outside your source tree:

```sh
DATASET="$HOME/gp-dataset"
WEIGHTS="$HOME/gp-track-weights"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python - "$DATASET" "$WEIGHTS" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np
from participants.track_model import fit_track_policy, load_track_policy, pixels

dataset, weights = map(Path, sys.argv[1:])
manifest = json.loads((dataset / "manifest.json").read_text())
train = set(manifest["split"]["train"]["shards"])
rng = np.random.default_rng(42)
images, labels = [], []
for row in manifest["shards"]:
    name = row["path"]
    if (name not in train or row["segment_type"] not in {"map_reference", "recovery"}
            or row.get("renderer", manifest.get("renderer")) != "godot"):
        continue
    with np.load(dataset / "shards" / name, allow_pickle=False) as shard:
        frames, actions = shard["frames"], shard["actions"]
        for i in rng.choice(len(frames), min(len(frames), 256), replace=False):
            images.append(pixels(frames[i]))
            labels.append(tuple(actions[i]))
if not images:
    raise SystemExit("No Godot map-reference or recovery samples in the training split")
weights.mkdir(parents=True)
path = weights / "track.weights.npz"
fit_track_policy(images, labels, rng).save(path)
load_track_policy(path)
print(f"Fit and reloaded {path} from {len(images)} samples")
PY
```

The stock `driver:Drive` loads `track.weights.npz` without edits. Stage only
that checkpoint in the weights repository. Follow the [submission checklist](SUBMISSION.md#before-submitting)
and [portal practice instructions](PRACTICE.md#portal-practice) to test the
pinned source and weights together.

## Build a custom model

Read `frames`, `speeds` and `actions` from your training shards as described in
the [dataset card](driving-dataset-card.md). Try adding measured speed
and consecutive frames as inputs. Previous-frame history is valid only
for adjacent control ticks from the same rollout; mask unavailable inputs.
Garage traffic annotations are not the live opponent radar. If you use your
own team telemetry, check what fields and valid history it actually records.

### Fine-tune a pretrained vision encoder

For a transfer-learning option, the template's
[`pretrained_train.py`](participants/pretrained_train.py) illustrates a
ResNet-18 truncated after its second residual stage. It combines a small
spatial grid with measured speed, fits a driving head with frozen ImageNet
features, then fine-tunes the second residual stage at a lower learning rate.
Use a PyTorch and torchvision build appropriate for your own training
machine. The reference trainer imports the organizer runtime and is not a
standalone template command; use the architecture as a reference in your
own dataset-only pipeline.

Export the trained model for offline inference and load only staged local
files in your policy. If you export the exact checkpoint format for
[`pretrained_policy.py`](participants/pretrained_policy.py), expose its
`Driver` as `Drive` in `driver.py` and stage only
`pretrained.weights.npz`. The default entry point does not select it
automatically.

### Distill a teacher

See the [distillation guide](DISTILLATION.md) for how to turn a larger
camera policy into a smaller student using garage data.
