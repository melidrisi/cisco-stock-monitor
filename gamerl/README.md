# GameRL

Multi-agent learning in sequential social dilemmas: spatial games whose incentives reduce to classical 2×2 games (Prisoner's Dilemma, Chicken, Stag Hunt, Coordination).

The goal is to reproduce and extend fast adaptive learning by game abstraction (FAL, FAL-SG; Elidrisi, Johnson, Gini and Crandall, 2012/2014). Instead of millions of trial-and-error steps, the agent abstracts the environment into a normal-form game, solves it, and maps the chosen strategy back into actions, so it can learn in a human-scale number of interactions.

## Contents
- `pqn_matrix_grid.py`: deep RL baseline in pure JAX. Two independent PQN agents play in a STORM-style 8×8 gridworld. Cooperate and defect coins set each agent's mixed strategy, and when agents meet they are paid according to a 2×2 payoff matrix. The payoff matrix can be changed between updates, ready for an adaptive teacher.
- `HANDOFF.md`: task list for continuing the work.
- `results/`: metrics from the first runs.

## Run
```bash
pip install -r requirements.txt
python pqn_matrix_grid.py --game pd      # or chicken, stag, coord
```

## First results (CPU, 5M env steps, about 2.5 min each, 1 seed)
| Game | Interactions per episode | Cooperation rate | Return |
|---|---|---|---|
| Prisoner's Dilemma | 0.45 → 3.45 | ~0.42 | ~7.1 |
| Stag Hunt | → 2.86 | ~0.53 | ~6.8 |

After 5M steps the deep RL agents have only just learned to meet each other, and neither game has converged. This is the sample-inefficiency that FAL-SG targets.

## Roadmap
1. FAL / FAL-Ensemble on repeated matrix games: ELPH prediction, targetable pairs, drift detection.
2. FAL-SG on the stochastic Prisoner's Dilemma and stochastic Chicken: path clustering into a meta-game.
3. FAL-SG against the PQN baseline in this gridworld, plus an adaptive teacher as a changing opponent.
