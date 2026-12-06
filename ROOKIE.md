# Rookie baseline: learn a clean, fast lap

The Rookie reference learns steering and target speed from visible road
geometry and measured speed. Its student uses a small quadratic model
and needs no map or network access at inference.

## Train on garage demonstrations

Start with the [current garage dataset](driving-dataset-card.md#download-and-verify).
Its map-reference and recovery shards supply teacher actions without
running a simulator. Use the manifest's training split and keep the test
split for evaluation. Training runs on your own compute; a small quadratic
model can be fit on CPU.

The legacy Rookie train and evaluate commands import organizer simulator
modules not shipped with the template. For a runnable baseline from this
checkout, [fit the NumPy track policy](TRAINING.md#train-for-grand-prix-v1)
on garage data. If you want to build your own Rookie-style model, use
[`rookie_policy.py`](participants/rookie_policy.py) as a reference: fit
steering and target speed on road-geometry features plus measured speed.
Mirror the inputs and steering labels together when augmenting examples.

## Package and practice

If you produce a checkpoint in the exact Rookie format, the template's
`driver:Drive` can load `rookie.weights.npz` without edits. Stage only
that file in the weights repository, not demonstrations or intermediates.
If you used the NumPy track baseline instead, stage only
`track.weights.npz`.

[Submit the pinned source and weights](SUBMISSION.md#submit-in-the-team-garage)
and use [portal practice](PRACTICE.md#portal-practice) to check whether the
car completes clean laps before comparing times. Inspect your results and
available telemetry before optimizing pace. Solo laps do not measure
wheel-to-wheel performance.
