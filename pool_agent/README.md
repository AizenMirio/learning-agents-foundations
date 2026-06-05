# Pool Agent

This folder contains a heuristic agent for a simulated billiards environment from the coursework setup.

## Authorship boundary

- `pool/agent.py` is the main personal contribution in this subproject.
- The rest of `pool/` contains the simulator and evaluation context used during the coursework. It should be presented as course infrastructure around the custom agent, not as a fully original game engine.

## Agent idea

The policy estimates shot difficulty using:

- cue-ball to object-ball distance,
- object-ball to pocket distance,
- angle geometry between cue ball, target ball, and pocket.

It then chooses the easiest shot candidate and converts the selected geometry into an aiming angle and shot force.

## Running

Run commands from this directory:

```bash
python pool/main.py --no-render --level-all --generate-stats
python pool/main.py --level-x 0
python generate_presentable_results.py
```

The no-render mode is useful for quick checks, while rendered mode is better for understanding the behavior of the heuristic.

The checked-in visual artifacts and deterministic evaluation summary live in [RESULTS.md](RESULTS.md). The checked-in summary uses a fixed seed for reproducibility, while the original coursework harness can vary slightly across runs.

## Supporting material

- `reports/report.pdf`: original written report from the coursework submission.

## Notes

- This is best framed as an environment-reasoning and policy-design exercise rather than a full RL training project.
- The simulator context is included so the policy can be run and inspected, not to claim that the full game environment was independently built from scratch.
