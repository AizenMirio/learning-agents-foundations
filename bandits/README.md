# Bandits

This folder contains the bandit portion of the coursework.

## Coverage

- `task1.py`: epsilon-greedy baseline, UCB, KL-UCB, and Thompson sampling.
- `task2.py`: simulation harness and regret plotting for two-arm comparisons.
- `task3.py`: a faulty-feedback bandit setting.
- `task4.py`: a multi-bandit setting with separate latent reward sources.

## What this demonstrates

- exploration-exploitation tradeoffs,
- confidence-bound methods,
- Bayesian sampling for arm selection,
- adapting policies to noisy or structured feedback.

## Running

Examples:

```bash
python task2.py
python generate_presentable_results.py
```

`task2.py` saves timestamped plots to [results](results). Those generated PNG files are ignored by git.

The checked-in figure and summary live in [RESULTS.md](RESULTS.md) and [figures](figures).

## Notes

- The assignment file names are intentionally preserved.
- The checked-in comparison plot is illustrative and is generated directly from the coursework implementations rather than from a rewritten benchmarking framework.
