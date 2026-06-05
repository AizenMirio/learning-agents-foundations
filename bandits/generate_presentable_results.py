"""Generate curated figures and a short summary for the bandit experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from task1 import KL_UCB, Thompson_Sampling, UCB
from task2 import simulate_task2, task2_part_a, task2_part_b


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures"
SUMMARY_CSV = FIGURES_DIR / "bandit_regret_summary.csv"


def build_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
        }
    )


def save_summary_table(p2_values, rows):
    lines = ["setting,algorithm,p2,average_regret"]
    for setting, algorithm, regrets in rows:
        for p2, regret in zip(p2_values, regrets):
            lines.append(f"{setting},{algorithm},{p2:.2f},{regret:.4f}")
    SUMMARY_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results_markdown(p2_values, task2a, fixed_gap_rows, config_text):
    md = f"""# Bandit Results

These figures were regenerated from the coursework code with a cleaner plotting script so the repository includes one presentable experiment section rather than only raw assignment files.

## Experiment setup

- Horizon: `{config_text['horizon']}`
- Simulations per point: `{config_text['num_sims']}`
- Task 2A: fixed `p1 = {config_text['fixed_p1']}` while varying `p2`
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
"""
    (ROOT / "RESULTS.md").write_text(md, encoding="utf-8")


def main():
    build_style()
    FIGURES_DIR.mkdir(exist_ok=True)

    horizon = 5000
    num_sims = 24
    fixed_p1 = 0.9
    p2_values = np.arange(0.1, 0.81, 0.1)

    task2a_ucb = task2_part_a(UCB, horizon, fixed_p1, p2_values, num_sims)
    fixed_gap_ucb = task2_part_b(UCB, horizon, p2_values, num_sims)
    fixed_gap_klucb = task2_part_b(KL_UCB, horizon, p2_values, num_sims)
    fixed_gap_ts = task2_part_b(Thompson_Sampling, horizon, p2_values, num_sims)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(p2_values, task2a_ucb, marker="o", linewidth=2.2, color="#1f77b4", label="UCB")
    axes[0].set_title("Task 2A: Fixed best arm, varying competitor")
    axes[0].set_xlabel("p2")
    axes[0].set_ylabel("Average regret")
    axes[0].legend()

    fixed_gap_x = p2_values
    axes[1].plot(fixed_gap_x, fixed_gap_ucb, marker="o", linewidth=2.0, label="UCB", color="#1f77b4")
    axes[1].plot(fixed_gap_x, fixed_gap_klucb, marker="s", linewidth=2.0, label="KL-UCB", color="#ff7f0e")
    axes[1].plot(fixed_gap_x, fixed_gap_ts, marker="^", linewidth=2.0, label="Thompson sampling", color="#2ca02c")
    axes[1].set_title("Task 2B: Fixed gap comparison")
    axes[1].set_xlabel("p2")
    axes[1].set_ylabel("Average regret")
    axes[1].legend()

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.35)

    fig.suptitle("Learning Agents Foundations: Bandit regret experiments", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "bandit_regret_overview.png", bbox_inches="tight")
    plt.close(fig)

    save_summary_table(
        p2_values,
        [
            ("task2a_fixed_best", "UCB", task2a_ucb),
            ("task2b_fixed_gap", "UCB", fixed_gap_ucb),
            ("task2b_fixed_gap", "KL-UCB", fixed_gap_klucb),
            ("task2b_fixed_gap", "ThompsonSampling", fixed_gap_ts),
        ],
    )
    write_results_markdown(
        p2_values,
        task2a_ucb,
        [fixed_gap_ucb, fixed_gap_klucb, fixed_gap_ts],
        {"horizon": horizon, "num_sims": num_sims, "fixed_p1": fixed_p1},
    )


if __name__ == "__main__":
    main()
