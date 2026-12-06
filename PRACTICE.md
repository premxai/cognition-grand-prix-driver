# Practice a lap

## Portal practice

Portal practice is the way to drive on the official public circuits. The
template includes only the toy simulator; you don't need a local copy
of the event simulator or maps to practice in the portal.

Race 1 has a **15-minute wall-clock practice window**. Open the
[team garage](https://cognition-grand-prix.vercel.app/garage) and
[submit both pinned repositories](SUBMISSION.md#submit-in-the-team-garage).
Each practice attempt runs solo in its own isolated policy sandbox. You can
resubmit before the cutoff; the latest entry locks automatically when
qualifying starts. The race follows with the grid set by qualifying.

The practice window is not the simulator's lap budget. An individual portal
attempt has a 130-second simulated cutoff and can end early when the
wall-clock window closes.

The weekend workflow also applies to later rounds. Public weekends use
Spielberg, Spa, Silverstone or Zandvoort; check the selected round and current
cutoff in the garage. If a previous weekend runs long, the portal can shift
the practice window to preserve its scheduled duration. Hidden weekends
accept and preflight revisions but do not offer a preview on the private
circuit. Revisions still lock automatically at the cutoff.

Public portal practice exercises tyre wear, compound choice and physical pit
stops. See the [policy fields and actions](SUBMISSION.md#tyres-and-pit-stops).
On the receipt, **Run details** offers a team-only
**Download practice telemetry (.jsonl.gz)** link when a trace is available.
Its `tyre` group includes compound, wear, grip and tyre age; its `pit` group
includes request and status, requested compound, completed stop count and
pit events. These groups are recorded telemetry, not fields passed to your
policy.

## Train and test on the starter track

Run these commands from this repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.train --output toy.weights.json
python -m participants.practice --weights toy.weights.json
```

The runner prints a JSON lap result. A valid result reports `completed`, at least one lap of progress and a simulated lap time. An off-track excursion, invalid steering output or step limit produces `"valid": false`, a reason, no lap time and a nonzero exit code. A checkpoint that cannot be loaded is a command error.

For a single train-and-lap smoke test, run:

```sh
python -m participants.selftest
```

## Adapter boundary

`PracticeSim.reset()` and `observe()` return the starter's `Observation`; `step(steering)` advances the simulation and reports track status, progress in laps and completion. The synthetic teacher and its training data are specific to the toy track. Use the [official worker contract](SUBMISSION.md#official-worker-abi-v1) and portal practice for a public-circuit submission.
