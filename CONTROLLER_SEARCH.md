# Offline ResNet controller search

The controller uses only onboard RGB, measured speed, sequential ticks, and the
car's track-limit counter. It uses no circuit identifier, map position, or racing
line at runtime. The existing worker still handles the mandatory stop.

- Project visible road ahead and along two angled rays. Blend the model's target
  speed with a preview limited by the remaining braking distance and estimated
  bend curvature.
- Derate target speed after strikes and filter increases more than decreases.
- Schedule steering gain and smoothing by the measured speed.

## Reproduce

Install the pinned public simulator from the [hill-climb harness](https://github.com/premxai/grand-prix-hillclimb)
and stage the unchanged ResNet checkpoint. Run from the driver checkout:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m tune_resnet --weights-dir /path/to/weights --jobs 4 --output search.json
```

CEM uses paired seeds 7 and 29 on Spielberg, Silverstone and Spa. The one-lap
screen excludes unfinished laps and every rollout with more than two strikes;
within the feasible set, rank by mean s/km plus 60 seconds per strike before
normalizing by length. The best controller must not regress any training track
and must finish ten continuous laps with at most two strikes on **each** training
scenario. The race-length check aborts immediately on the third strike. The
single-car simulator counts track-limit excursions and walls, not contact with
opponents, and does not simulate traffic, tyres or pit stops.

Freeze the training winner before evaluating Zandvoort. To score a winner
without changing the default entry point, use the harness from its checkout:

```sh
export GP_CEM_REPORT=/absolute/path/to/search.json
python -m gp_harness.score --policy /path/to/driver --weights-dir /path/to/weights \
  --entry-point tune_resnet:Candidate --seeds 100 101 102 --latency-budget-ms 25 \
  --output candidate.json
python -m gp_harness.replica lap --policy /path/to/driver --weights-dir /path/to/weights \
  --entry-point tune_resnet:Candidate --seeds 100 101 --output replica-candidate.json
```

Compare against the same commands with the original driver and the same seeds.
The race worker never starts the tuner or reads its report. The synthetic
pit-stop test and local CPU latency sample are not substitutes for race practice.

## Results for the pinned ResNet-18

Source baseline: `f536d8cd9301a31830c6f4a7c84217cac5a9c91f`. Weights:
`premxai/cognition-grand-prix-driver-weights@a9a9a2ec04ff8ca747de9f0a54a6f4647eebc5d4`.
Optimizer seed 42, four generations of eight candidates, 192 one-lap rollouts.
The selected controller went from 149.980 to 139.801 s/km on the training seeds.
It finished all six training races (10 consecutive laps each) with zero strikes.

Paired mean s/km on fresh seeds (lower is better). All baseline and candidate
laps were clean, with zero track-limit strikes and no detected collisions.

| Circuit | Stock baseline | Stock tuned | Godot replica baseline | Godot replica tuned |
| --- | ---: | ---: | ---: | ---: |
| Spielberg | 147.975 | 138.431 | 211.608 | 181.433 |
| Silverstone | 153.366 | 141.560 | 210.991 | 181.465 |
| Spa | 148.785 | 139.059 | 218.606 | 185.034 |
| Zandvoort (held out) | 162.353 | 148.684 | 217.885 | 188.174 |

Stock seeds: 100, 101, 102. Replica seeds: 100, 101. On held-out Zandvoort
the tuned controller also finished two 10-lap races per renderer with zero
strikes. On 200 local 320×240 calls, the final entry measured 14.123 ms p99 /
17.233 ms max on a dedicated CPU core, vs. 29.712 ms p99 / 31.864 ms max during
the parallel scoring run. The synthetic pit check passed (hard to medium on
lap 2). These tests don't establish H100 timing or safety in traffic.

`driver:Drive` uses the frozen `TUNED_CONTROLLER` for ResNet weights only.
