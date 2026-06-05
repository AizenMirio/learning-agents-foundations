# MDP Generator

This folder contains a compact script for generating random Markov Decision Processes.

## File

- `generateMDP.py`: emits an MDP specification to stdout for either episodic or continuing settings.

## Example usage

```bash
python generateMDP.py --S 8 --A 2 --gamma 0.95 --mdptype continuing
python generateMDP.py --S 12 --A 3 --gamma 0.9 --mdptype episodic
```

## What it is useful for

- creating synthetic environments for planning experiments,
- understanding transition structure and terminal states,
- building intuition for how MDPs are encoded before using larger RL frameworks.

## Notes

- The script preserves the original coursework interface and printed output format.
- It is a small utility rather than a standalone polished project, which is exactly the right role for it inside this repo.
