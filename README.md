# Reward Normalization and the Limits of Policy-Gradient Direction Recovery

Reproduction code for the mathematical checks and controlled contextual-bandit experiments in the manuscript. The scripts use synthetic examples. No external data, model weights or GPU are required.

## Reproduce the results

Use Python 3.12.7 in a fresh virtual environment with assertions enabled. Allow at least 150 MB of free space for outputs. Run the following commands from the repository root in a writable directory.

```sh
python -m pip install -r requirements.txt
python supplement/run_all.py
python experiments/run_all.py
python experiments/fig_geometry.py
```

The nine [verification scripts](supplement/README.txt) check finite examples and identities. The [experiments](experiments/README.md) cover alignment, sensitivity to perturbations, recovery from sampled updates and short training runs. The last command generates the analytical diagram.

See `experiments/results/` for the plots, CSV tables and training trajectories in `e3_raw.npz`. The scripts create output directories and overwrite their named outputs on reruns.
