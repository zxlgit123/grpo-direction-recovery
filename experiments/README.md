# Controlled bandit experiments

Run `python run_all.py` in this directory with assertions enabled. Use Python 3.12, NumPy 2.3.5, SciPy 1.17.1 and Matplotlib 3.11.1 for the tested configuration. No external data or GPU. The scripts create results/ next to this file and replace their named outputs. Allow 150 MB free for a run, more for an independent replay.

- e1.py generates alignment grids (fixed and bounded scales overlap), an equal-gap anchor, Monte Carlo checks, summary and heatmap. Blank cosine means at least one vector is zero. PCG64 seeds 5100–5123.
- e2a.py probes deterministic singular-vector noise. Empty inverse estimates indicate rank loss or saturation. e2b.py records one row per method per report. Seed vectors are [5200, case index, group count]. The three methods share each draw. Budget is the number of groups for sample rows and noise radius for box rows. A zero call means no nonzero direction. True-zero errors are separate. e2c.py compares paired layers, bounded fits and the unbounded scale attack, without random sampling.
- e3.py stores J in e3_raw.npz by scenario, group size, replicate, learning rate, method and step (including initialization). PCG64 seeds start at 5300 and are shared within each scenario, group size and replicate. Uncertainty bands are pointwise. Each trajectory uses 4096 sampled actions.
- manifest.json records software and numerical file hashes. Run python fig_geometry.py separately for the analytical illustration.

## Direct observation check

`e2b_direct.csv` is a post hoc comparison on the same 12,800 sampled E2B trials. Join to the sample rows of `e2b_raw.csv` by case, budget and rep. Each draw represents a batch of independent projected updates at one fixed parameter. The direct rule uses the distinct nonzero values actually observed, with no context labels or population moments. This is richer feedback than retaining only empirical averages.

For deterministic rewards, exactly opposite features, group size two and an outer offset of 1/16, a positive observation determines the first gap and a negative observation determines the second. The estimator uses exact fractions. Missing values are blank. A blank direction denotes abstention when either sign is absent. Direction 0 denotes a recovered stationary point. The comparison assumes exact group updates and gives no robustness guarantee for noisy or rounded observations.
