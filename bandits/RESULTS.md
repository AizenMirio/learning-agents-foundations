# Bandit Results

These figures were regenerated from the coursework code with a cleaner plotting script so the repository includes one presentable experiment section rather than only raw assignment files.

## Experiment setup

- Horizon: `5000`
- Simulations per point: `24`
- Task 2A: fixed `p1 = 0.9` while varying `p2`
- Task 2B: fixed arm gap of `0.1` while varying `p2`
- Sweep range: `p2 in [0.1, 0.8]`

## Curated figures

![Bandit regret overview](figures/bandit_regret_overview.png)

## Short takeaways

- UCB regret grows as the second arm approaches the best arm, which matches the harder exploration setting in Task 2A.
- In the fixed-gap comparison, KL-UCB is consistently competitive and usually stronger than vanilla UCB on the sampled settings.
- Thompson sampling is included as a useful Bayesian baseline, even though it was not the main focus of the original Task 2 plotting prompt.
- These curves come directly from the coursework implementations, so they are best read as illustrative experiments rather than a production benchmarking suite.

## Data

The curve values used for the figure are saved in `figures/bandit_regret_summary.csv`.
