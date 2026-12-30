# How Does Data Quality Affect Imitation Learning and Offline RL Performance?

## Task
Simulated 2D pick-and-place: move an object to a target within 80 steps.
State has gripper, object, target positions and gripper open/close.
Action is gripper move (dx, dy) and grip.

## Data and quality pipeline
- 600 trajectories collected: 400 expert, 200 noisy.
- Pipeline thresholds were not changed.
- Rejected: 197 of 600 (32.8%). Kept (filtered): 403.
- Rejection breakdown (`report/rejection_breakdown.md`):
  - All 197 rejected episodes are noisy episodes. 0 of 400 expert episodes were rejected.
  - Reasons (multi-label): task_failure 196, high_jerk 99, outlier 5.
  - By outcome: 196 failed, 1 succeeded (rejected for high_jerk).
- Random-removal baseline: drop 197 of 600 at random (seed 0), keep 403.

## Evaluation leak found and fixed
- Old evaluation: `evaluate.py` and `collect_data.py` both used
  `np.random.default_rng(0)`. This gave 100/100 overlap between evaluation
  start states and the first 100 training episode start states.
- Old results are stored in `results/leaky/` and marked as leaky.
- Fix: a new fixed set of 100 evaluation start states from seed 20261230.
  Code compares actual start states (not only seeds) against all 600
  collected episodes and fails on any overlap. The same 100 start states
  are used for every method, dataset and training seed.
- The new start states have no overlap with the collected episodes.

## Training setup
- BC (imitation learning): 20 epochs, batch 256, lr 1e-3.
- IQL (offline RL): 5000 steps, batch 256, lr 3e-4, beta 1.0, tau 0.7.
- Same hyperparameters and steps for raw, filtered and random data.
- 3 training seeds (0, 1, 2) for each method and dataset.
- 100 rollouts per run on the fixed evaluation start states.
- Results are in `results/fixed/`; summary in `results/fixed/summary.json`.

## Results (success rate)

### Old leaky evaluation (1 seed, affected by leakage)
| Method | Raw | Filtered |
|--------|-----|----------|
| BC (imitation learning) | 0.41 | 0.99 |
| IQL (offline RL) | 0.85 | 1.00 |

### New fixed evaluation (3 seeds, mean ± std)
| Method | Raw | Filtered | Random removal |
|--------|-----|----------|----------------|
| BC (imitation learning) | 0.573 ± 0.280 | 0.900 ± 0.030 | 0.733 ± 0.110 |
| IQL (offline RL) | 0.873 ± 0.093 | 0.983 ± 0.012 | 0.813 ± 0.050 |

Per-seed success rates:
- BC raw: 0.25, 0.74, 0.73
- BC filtered: 0.93, 0.87, 0.90
- BC random: 0.68, 0.86, 0.66
- IQL raw: 0.77, 0.95, 0.90
- IQL filtered: 0.97, 0.99, 0.99
- IQL random: 0.76, 0.86, 0.82

Plot: `report/success_comparison.png`
GIF of a successful filtered-data IQL rollout: `report/rollout_filtered.gif`

## Findings
- With the fixed evaluation, filtered data is best for both methods:
  BC 0.900, IQL 0.983.
- BC: random removal (0.733) falls between raw (0.573) and filtered (0.900).
- IQL: random removal (0.813) is lowest, below raw (0.873).
- Raw data is worst for BC (0.573). For IQL, raw (0.873) is second
  best, just below filtered (0.983).
- The old numbers are not comparable to the new ones. The seed count and
  the start states both changed, and BC raw went up (0.41 -> 0.573).
  So the leak did not simply raise the old numbers.
- BC raw has high variance across seeds (0.25 to 0.74).

## Limitations
- One small 2D simulator and a fixed 80-step horizon.
- Only 3 training seeds; std over 3 seeds is noisy.
- Random removal uses one fixed dropped set (seed 0), not one per seed.
- Expert demonstrations are scripted, not human.
- The filter removes rejected episodes by score. All 197 rejected episodes
  are noisy, and 196 of them failed the task. So the results mainly show
  that removing failed demonstrations helps, not that smoothness scoring
  helps. Filtering on task success alone and comparing would be a better
  next experiment.
- IQL hyperparameters were not tuned per dataset; the old leaky IQL
  checkpoint was trained with 5000 steps as well, but the old and new
  numbers also differ because the evaluation start states changed.
- The GIF is a simple 2D plot, not a 3D robot render.
