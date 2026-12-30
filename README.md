# Physical AI: Imitation Learning and Offline RL

A small end-to-end project: collect pick-and-place demonstrations in a built-in
2D simulator, run an automated data quality pipeline, and compare BC (imitation
learning) and IQL (offline RL) trained on Raw, Filtered, and Random-removal data.

## Folder structure
- `data_collection/` - simulator task and data collection
- `quality_pipeline/` - labeling, smoothness scoring, filtering, breakdown, random removal
- `training/` - BC and IQL training, multi-seed experiment runner
- `evaluation/` - fixed evaluation states, evaluation, summary, plot, GIF
- `report/` - report, plots, breakdown, GIF
- `results/fixed/` - new results (valid)
- `results/leaky/` - old results (affected by evaluation leakage; do not use)

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

Run from the project root.

```bash
# 1. Collect data (400 expert + 200 noisy episodes)
python -m data_collection.collect_data --num_expert 400 --num_noisy 200 --out data/trajectories.h5

# 2. Quality pipeline (thresholds unchanged)
python -m quality_pipeline.run_pipeline --input data/trajectories.h5

# 3. Rejected-episode breakdown
python -m quality_pipeline.rejection_breakdown --input data/trajectories.h5

# 4. Fixed evaluation start states (fails on any overlap with collected states)
python -m evaluation.build_eval_states --data data/trajectories.h5 --out data/eval_start_states.npz --seed 20261230 --n 100

# 5. Random-removal baseline (drop 197 at random, seed 0)
python -m quality_pipeline.random_removal --input data/trajectories.h5 --out data/random_removal.h5 --seed 0

# 6. Train BC and IQL on 3 datasets with 3 seeds each (18 runs) and evaluate
python -m training.run_experiments

# 7. Summarize (mean ± std)
python -m evaluation.summarize --dir results/fixed --out results/fixed/summary.json

# 8. Plot
python -m evaluation.plot_results --summary results/fixed/summary.json --out report/success_comparison.png

# 9. GIF of a successful filtered-data IQL rollout
python -m evaluation.record_gif --type rl --ckpt checkpoints/fixed/iql_filtered_seed0/rl.pt --out report/rollout_filtered.gif
```

Training settings (same for all datasets): BC 20 epochs, batch 256, lr 1e-3;
IQL 5000 steps, batch 256, lr 3e-4, beta 1.0, tau 0.7. Evaluation uses the
same 100 start states for every run.

## Results (success rate, 3 seeds, 100 rollouts)

| Method | Raw | Filtered | Random removal |
|--------|-----|----------|----------------|
| BC (imitation learning) | 0.573 ± 0.280 | 0.900 ± 0.030 | 0.733 ± 0.110 |
| IQL (offline RL) | 0.873 ± 0.093 | 0.983 ± 0.012 | 0.813 ± 0.050 |

![Success rate comparison](report/success_comparison.png)

GIF of a successful filtered-data IQL rollout: `report/rollout_filtered.gif`

## Evaluation leakage note
Old results used evaluation start states seeded the same way as the training
data, which gave 100/100 overlap. Old numbers are in `results/leaky/` and are
marked leaky. The fix uses a new fixed set of 100 start states and checks the
actual states against all 600 collected episodes, failing on any overlap.
Old leaky: BC 0.41/0.99 (raw/filtered), IQL 0.85/1.00.
New fixed: see table above.
The old numbers are not comparable to the new ones: the seed count and the
start states both changed, and BC raw went up (0.41 -> 0.573). So the leak
did not simply raise the old numbers.

## Limitations
- Small 2D simulator, 80-step horizon, scripted expert.
- Only 3 training seeds.
- Random removal uses one fixed dropped set.
- The filter removes rejected episodes by score. All 197 rejected episodes
  are noisy, and 196 of them failed the task. So the results mainly show
  that removing failed demonstrations helps, not that smoothness scoring
  helps. Filtering on task success alone and comparing would be a better
  next experiment.
- The GIF is a simple 2D plot, not a 3D robot render.
