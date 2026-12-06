# Offline teacher → student

Distillation uses a larger policy's steering and speed predictions to
train a smaller one. Use the [garage dataset](driving-dataset-card.md#download-and-verify)
and your own compute (local or cloud). A GPU you provide can speed up
teacher training; the event does not provide training GPUs.

## Train from downloaded shards

1. Select Godot map-reference and recovery shards from the manifest's
   training split. Use onboard frames and measured speeds as inputs,
   with steering and target speed as labels. Keep held-out shards out
   of both teacher and student training.
2. Fit a larger teacher to the reference actions and freeze it. Run it
   over the training inputs to collect continuous steering and speed
   predictions. If you mirror frames as augmentation, mirror the
   corresponding steering targets as well.
3. Fit a smaller student on a blend of teacher predictions and original
   labels. The reference recipe starts with 80% teacher and 20% original
   labels. Compare the models on the same held-out data before practice.

[`participants/distill/train.py`](participants/distill/train.py) shows
this approach with pooled RGB, measured speed, and a three-hidden-layer
teacher and two-hidden-layer student. Its CLI imports organizer runtime
modules not in the template; use the code as an implementation reference,
not as a command to run from this checkout. For a runnable dataset-only
baseline, see [Train for Grand Prix v1](TRAINING.md#train-for-grand-prix-v1).

## Refit the fast student's speed for lighting shifts

Use clean RGB training shards (`frames` and measured `speeds` in m/s), keeping
evaluation circuits out of the fit:

```sh
python -m participants.fast_student_lighting \
  --checkpoint baseline/fast-student.weights.npz \
  --data training/*.npz --output-dir lighting-candidate
```

The clean student's speed is the target for brightness, contrast, RGB-tint,
and gamma variants of the same frame. The fit regularizes toward the original
speed output and leaves the encoder, steering readout, and controller unchanged.
Benchmark the exported checkpoint with fixed camera seeds and both clean and
altered frames, then compare track limits and lap times before using it.

## Package and compare in portal practice

Expose the student as `Drive` in your source repository's `driver.py` and
stage only the student's inference weights. If you export the exact format
used by [`participants/distill/policy.py`](participants/distill/policy.py),
stage `distill.weights.npz` and re-export
`from participants.distill.policy import Driver as Drive`. The default
entry point does not load this format automatically. The reference
student uses NumPy at inference.

[Submit the pinned repositories](SUBMISSION.md#submit-in-the-team-garage)
and use [portal practice](PRACTICE.md#portal-practice) to compare valid
laps, best lap times and reported timeouts on the same public circuit as
the schedule allows. Check that the smaller model still drives reliably.
The practice action deadline is 100 ms; a pass there does not show that
the model meets the 50 ms race action deadline. Keep datasets and teacher
training checkpoints out of the submission.
