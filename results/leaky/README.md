# Leaky results (do not use)

These result files were produced before the evaluation leak was fixed.

Problem: `evaluate.py` used `np.random.default_rng(0)` for evaluation start
states, and `collect_data.py` also used `np.random.default_rng(0)`. This made
all 100 evaluation start states equal to the first 100 training episode start
states (100/100 overlap, checked on actual states).

They are kept only for the side-by-side comparison in `report/report.md`.
Use `results/fixed/` for valid results.
