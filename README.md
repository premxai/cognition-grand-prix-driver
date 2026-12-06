# Cognition Grand Prix contestant starter

This is the starter kit for building and submitting a Cognition Grand Prix driver.
It includes example drivers, training code, and a toy track for local tests.
Train with the garage dataset, then try your driver on an official circuit in portal practice.

## Quick start

1. **Get the data.** Sign in to the [team garage](https://cognition-grand-prix.vercel.app/garage) and follow the [dataset download and verification steps](driving-dataset-card.md#download-and-verify).
2. **Run the [local toy smoke test](#local-toy-smoke-test).** It checks that the starter works on your machine.
3. **Train a driver.** [Fit the NumPy baseline](TRAINING.md#train-for-grand-prix-v1) on your own CPU, or build your own model. Teams arrange their own compute, local or cloud. The event does not provide training GPUs.
4. **Submit and practice.** [Submit your source and weights](#what-to-submit) in the garage, then use [portal practice](PRACTICE.md#portal-practice) to check the driver you submitted.

<a name="start-here"></a>

## Local toy smoke test

Use Python 3.10 or newer. From the root of this repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.selftest
```

The smoke test trains a model, saves and reloads its weights, and drives one lap.
Look for `"valid": true` and `"reason": "completed"`. The test needs no dataset,
cloud account, or model download.

To save toy weights for [another local run](PRACTICE.md#train-and-test-on-the-starter-track):

```sh
python -m participants.train --output toy.weights.json
```

Toy weights are for the toy track only. This kit does not include the official
simulator, circuit assets, or race operations files.

## Local practice simulator

The [standalone simulator](https://github.com/Zakee47/cognition-grand-prix-sim)
lets you drive a practice lap on Spielberg (Austrian), Silverstone (British),
Spa (Belgian), or Zandvoort (Dutch). From this repository's root, set
`WEIGHTS_DIR` to the directory containing a compatible checkpoint:

```sh
python -m pip install git+https://github.com/Zakee47/cognition-grand-prix-sim.git
gp-sim lap --track spielberg --policy . --weights-dir "$WEIGHTS_DIR"
```

See the simulator README for instructions to train a compatible Rookie checkpoint.
Local public-circuit laps are practice only. Pinned submissions are officially
validated only on the [portal](https://cognition-grand-prix.vercel.app/garage).

## Hardware and runtime

- **Official environment:** Python 3.12, PyTorch 2.6.0, and CUDA 12.4 (`cu124`). Each practice attempt and qualifying run requests one NVIDIA H100 in an isolated environment. In the race, all drivers share one H100.
- **Time to respond:** 100 ms per action in practice and qualifying, 50 ms in the race. This is the full request and reply, including decoding and sending the response, not just model inference. Rendering is outside that limit.
- **Time to start:** 10 seconds for the portal's preflight check, 15 seconds for practice, qualifying, and racing. Importing your driver, creating it, and loading weights must finish in that time. Setting up the isolated environment does not count toward the limit.
- **Size limits:** Each submitted repository can have up to 100 MiB total and 2,000 files. No file can exceed 25 MiB.

Your driver receives a 320×240 RGB image, speed, and race observations. It
returns steering and target speed, with optional pit commands. See the
[driver inputs and outputs](SUBMISSION.md#official-worker-abi-v1) for fields and units.

## What to submit

In the [team garage](https://cognition-grand-prix.vercel.app/garage), enter:

- **Source:** The GitHub repository root URL and its full 40-character commit SHA.
- **Weights:** The Hugging Face model repository root URL and its own full 40-character commit SHA.

Make both repositories accessible to the organizers. The model repository
can be private, but it must not be gated. Keep weights and secrets out of
the source repository. Check your receipt for the portal's validation result.
Starting from an export? [Commit your source and get its SHA](SUBMISSION.md#local-intake-rehearsal).

The portal loads `driver:Drive`. This research branch's entry point requires
`compact-gate-ppo.weights.npz` from
[`premxai/cognition-grand-prix-driver-weights@c941c7b61063198fdeb3bda6cac1fcc16a6eadb8`](https://huggingface.co/premxai/cognition-grand-prix-driver-weights/tree/c941c7b61063198fdeb3bda6cac1fcc16a6eadb8).
The checkpoint is verified and the driver warms up in `load()`. It does not
download anything or read files during steps. This revision is a practice
candidate only, not an official entry. The lowercase `driver:drive` still
loads the legacy checkpoints for local tools.

The compact policy waits up to 15 ms for a single in-flight inference. On a
miss it uses the current camera frame to estimate the road centerline and
choose steering and speed; it does not queue another frame while inference is
busy or apply a late result. Both paths still run the traffic and tyre/pit
logic. This is a soft inference budget, not a guarantee on total reply time:
process scheduling, the Python GIL, and runner-side request/reply overhead
can still cause misses.

You can replace your submission before the cutoff in the
[15-minute practice window](PRACTICE.md#portal-practice). Your latest entry
locks when qualifying starts. Qualifying determines the starting grid.

## Find the right guide

- [Training](TRAINING.md): fit the baseline or build your own driver.
- [Rookie](ROOKIE.md): use road geometry and speed for a small model.
- [Distillation](DISTILLATION.md): train a smaller model from a larger one.
- [Submission](SUBMISSION.md): check the driver interface and package your files.
- [Practice](PRACTICE.md): run in the portal or test on the toy track. See the [toy practice rules](RULES.md) for what counts as a valid local lap.

## Where to edit

- [`driver.py`](driver.py) exposes the official driver. The default implementation in [`participants/worker_policy.py`](participants/worker_policy.py) loads weights from the directory supplied by the runner. See the [CPU loading example](participants/cpu_safe_loading_example.py) to load local weights without downloads.
- [`participants/model.py`](participants/model.py) and [`participants/train.py`](participants/train.py) implement the toy model and train it on steering demonstrations. You can replace the model and its factory while keeping the local practice interface.
- [`participants/config.py`](participants/config.py) sets the toy camera, speed, timestep, and lap limit. [`participants/sim_adapter.py`](participants/sim_adapter.py) handles reset, observation, and step; its teacher is only for training.
