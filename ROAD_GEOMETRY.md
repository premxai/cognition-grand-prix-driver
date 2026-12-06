# GP2 road geometry experiment

The experimental `driver:Drive` retains GP2's frozen ResNet and learned speed output. A linear head on its projected image features predicts the signed offset from the centreline, its relative heading, six one-metre mean signed curvatures, and the distance to the first road edge on the forward ray (up to 12 m). The controller integrates the predicted line, chooses a speed-dependent lookahead, and steers with pure pursuit. Predicted bends and free road can lower the learned speed target. The existing strike derate, opponent guard and mandatory lap-2 pit stop still apply.

## Reproduce the head

Use Python 3.12 and the [hill-climb scorer](https://github.com/premxai/grand-prix-hillclimb) at `3769ff12e72c94358e79a0379aa3bc13ab82ab02`, with its pinned simulator installed. Run from this checkout with `HILLCLIMB` pointing to the scorer checkout and `GARAGE_ZIP` to the expanded garage dataset:

```sh
mkdir -p weights/gp2
curl -fsSL \
  https://huggingface.co/premxai/cognition-grand-prix-driver-weights/resolve/a9a9a2ec04ff8ca747de9f0a54a6f4647eebc5d4/vision-resnet.weights.npz \
  -o weights/gp2/vision-resnet.weights.npz
mkdir -p weights/geometry
cp weights/gp2/vision-resnet.weights.npz weights/geometry/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$HILLCLIMB" \
  "$HILLCLIMB/.venv/bin/python" -m participants.road_geometry_train \
  --garage "$GARAGE_ZIP" --base-weights weights/gp2 --output weights/geometry
```

Training replays the map-reference perturbations on Spielberg, Silverstone and Spa and checks that each pose's replayed speed matches the shard. It uses the 7,200 garage poses, their horizontal reflections, and stock/replica rerenders of 1,600 of those poses per track per renderer. Rerenders use training-shard seeds, not evaluation seeds. No Zandvoort shard or centreline is used for training. The inherited GP2 backbone is the same for both policies; the holdout applies to the new head and controller, not a claim about GP2's prior training.

The resulting `road-geometry.weights.npz` is staged next to the existing ResNet checkpoint and is not published. All checkpoint I/O and initialization happen in `load()`; `drive()` sees only worker observations.

## Evaluate

In the scorer checkout, run `python -m gp_harness.score` and `python -m gp_harness.replica lap` with the candidate's absolute `--policy` path and `--weights-dir` pointing to `weights/geometry`. Run the same commands on GP2 source `4abff1d1ba5f5e0f8e1918bad567048cb73d06e7` with `weights/gp2`. Defaults pair seed 100 and 101 on all four circuits. Both commands measure practice-lap track-limit excursions, not official multi-car race strikes.
