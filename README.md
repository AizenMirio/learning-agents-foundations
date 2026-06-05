# Learning Agents Foundations

This repository contains earlier coursework in reinforcement learning and sequential decision making from IIT Bombay.

It is being published as archived coursework, not as a research project or production-quality RL framework. The goal is simply to preserve a few foundational implementations and experiments in a clean, honest form.

For a breakdown of personal work versus provided coursework context, see [ATTRIBUTION.md](ATTRIBUTION.md).

## Contents

- `bandits/`: coursework implementations of epsilon-greedy, UCB, KL-UCB, Thompson sampling, faulty bandits, and multi-bandit variants.
- `mdp/`: a small random MDP generator for episodic and continuing settings.
- `pool_agent/`: a heuristic billiards agent plus the simulator context used to evaluate it.

## Preview

Bandit experiment summary:

![Bandit regret overview](bandits/figures/bandit_regret_overview.png)

Pool-agent simulation:

![Pool agent simulation](pool_agent/figures/level_3_simulation.gif)

## Authorship

- The bandit implementations and experiment scripts are personal coursework solutions.
- The MDP generator is personal coursework code.
- In `pool_agent/`, the shot-selection logic in `pool/agent.py` is the main personal contribution.
- The rest of the `pool/` directory is simulator and evaluation context from the coursework setup and should not be read as a claim that the full environment was built independently from scratch.

## Running

Install dependencies:

```bash
pip install -r requirements.txt
```

Representative commands:

```bash
python bandits/task2.py
python mdp/generateMDP.py --S 10 --A 2 --gamma 0.95 --mdptype episodic
cd pool_agent
python pool/main.py --no-render --level-all --generate-stats
```

To regenerate the checked-in figures and summaries:

```bash
python bandits/generate_presentable_results.py
python pool_agent/generate_presentable_results.py
```

## Results

- [bandits/RESULTS.md](bandits/RESULTS.md): regret plots and a short summary of the bandit experiments.
- [pool_agent/RESULTS.md](pool_agent/RESULTS.md): deterministic simulator stats, contact sheets, and a gameplay GIF for the pool agent.
