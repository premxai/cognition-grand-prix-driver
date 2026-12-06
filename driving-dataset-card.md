# Cognition Grand Prix driving dataset

The event training corpus includes reference laps, mistake recovery, and
race traffic with tyre wear. The expanded release adds starting grids,
side-by-side and overtaking examples, and a circuit-level evaluation split.
The public circuits are Spielberg, Spa, Silverstone and Zandvoort. See the
downloaded manifest for the exact shards and renderer. Use the manifest's
training and test split when present; Zandvoort is held out in the expanded
release.

Race 1 uses real circuit widths (roughly 12–15 m) in both the physics and the
Godot onboard view. Retrain on data from the new geometry. Do not mix
old-width shards or renders into that training set.

## Download and verify

Open the [Grand Prix team garage](https://cognition-grand-prix.vercel.app/garage).
Sign in with your invited email and create or join your team. When the
download is enabled, select **Download dataset**. No Hugging Face account
or token is needed. If the download is unavailable, ask the organizers
for help with garage access. The starter can still run its
[toy smoke test](README.md#start-here), but it cannot regenerate the
official circuit data.

For race 1, use this pinned release (40 shards, 67,843 frames), not an older
ZIP or a mirror:

| Archive | `grand-prix-driving-dataset-expanded.zip` |
| --- | --- |
| Hugging Face revision | `06e1fb52918ce8dacbce09f97fd24e1268612b7a` |
| Size | 2,579,837,959 bytes |
| SHA-256 | `117be506f208c040af213bb5f9a352bba085869b53a8b009f860827d5c2af8ad` |

Verify the ZIP before extracting:

```sh
ZIP="$HOME/Downloads/grand-prix-driving-dataset-expanded.zip"
printf '%s  %s\n' '117be506f208c040af213bb5f9a352bba085869b53a8b009f860827d5c2af8ad' "$ZIP" \
  | sha256sum -c - && unzip "$ZIP" -d "$HOME/gp-dataset"
```

Verify the downloaded archives before training (Python 3.11+):

```sh
export DATASET="$HOME/gp-dataset"
python - "$DATASET" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = json.loads((root / "manifest.json").read_text())["shards"]
if not rows or len({row["path"] for row in rows}) != len(rows):
    raise SystemExit("Expected distinct shards in the downloaded manifest")
for row in rows:
    with (root / "shards" / row["path"]).open("rb") as shard:
        if file_digest(shard, "sha256").hexdigest() != row["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {row['path']}")
print(f"Verified {len(rows)} shard SHA-256 hashes")
PY
```

Each shard is a NumPy archive readable with `numpy.load(path, allow_pickle=False)`.
The main arrays are `frames` (uint8 RGB, N×H×W×3), `speeds` (m/s) and
`actions` (steering radians, target speed m/s). Legacy NumPy shards use
120×160 images; Godot shards use 240×320. The traffic
shards include `tyre_wear`, `has_traffic`, and `opponents_ahead`; overtaking
shards also label `side_by_side`, `overtaking`, and `gap_ahead_m`. These
labels are not the live four-slot radar. Prefer Godot data for race-camera
training. Keep the dataset and credentials out of submissions.

For motion training, pair frames only within a real rollout, in the same shard
and episode (`episode_ids`), with consecutive control ticks (`ticks`). Do not
pair independent pose samples or stride-sampled rows that skip a control tick.
If your own capture includes `has_previous_frame`, process chunks in order
for one car: when that flag is true, use the frame at the preceding tick,
which may be in the previous chunk.
When false, handle the sample like the first observation of a run.
