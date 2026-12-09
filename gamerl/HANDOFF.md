# GameRL — Handoff for the coding agent

## Project goal
Study multi-agent learning in **sequential social dilemmas**: spatial, temporally extended games whose incentives reduce to classical 2×2 games (Prisoner's Dilemma, Chicken, Stag Hunt, Coordination). The research angle is an **adaptive environment**: a "teacher" that changes the payoff matrix during training (e.g. moving it across the PD ↔ Chicken boundary) and how that shapes the emergence of cooperation.

## Current state
- `pqn_matrix_grid.py`: a single-file, pure-JAX script. **It has never been run**: it passes a syntax check, but JAX wasn't available where it was written. Expect to fix small bugs on the first run.
  - Environment: STORM-style 8×8 gridworld. Agents collect cooperate coins and defect coins, and their inventory sets a mixed strategy. When the agents are adjacent and either one presses INTERACT, both get the expected payoff of the 2×2 game, their inventories are emptied, and they respawn. Each agent can see the other's inventory.
  - Agents: 2 independent PQN learners (no replay buffer or target network, LayerNorm MLP, Peng's Q(λ) targets, 256 vectorized envs).
  - Games via `--game`: `pd`, `chicken`, `stag`, `coord`.
  - The payoff matrix is an argument to the jitted `update()`, so it can change between updates without recompiling. Look for `TEACHER HOOK` in `main()`.
  - Output: `metrics_<game>.csv` with env_steps, eps, loss, return_a0/a1, interactions_per_ep, coop_a0/a1.

## Task 1: set up and get it running
```bash
cd ~/workspace/GameRL
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip jax flax optax
python pqn_matrix_grid.py --game pd --total-steps 2000000
```
- The machine is an Apple Silicon Mac, so CPU JAX is fine. Don't attempt CUDA.
- If `jax.tree_util` or `optax` APIs have changed, fix the code but keep the behavior the same.
- Fix any shape or dtype errors without changing the environment rules described above.

## Task 2: sanity-check the results
Run each game for about 5M steps with 3 seeds (`--seed 0/1/2`). Expected qualitative results:
- `pd`: the cooperation rate falls toward 0 (defecting is dominant).
- `stag`: cooperation stays noticeably higher than in `pd`.
- `chicken`: mixed or intermediate cooperation.
- `interactions_per_ep` should rise above 0 early in training. If it stays at about 0, agents aren't learning to meet. Check the adjacency and interact logic first.

If `pd` and `stag` look the same, treat it as a bug and investigate the reward, the targets and the inventory observations.

Add `plot_metrics.py`, which reads the `metrics_*.csv` files and plots cooperation rate and return against env steps, one line per game, with a mean ± std band over seeds. Save the plots to `plots/`.

## Task 3: adaptive environment (teacher)
Implement `teacher.py` and wire it in at `TEACHER HOOK`:
- Parameterize the game as a symmetric matrix `[[R, S], [T, P]]`.
- First teacher, a simple feedback controller: if recent cooperation is above a threshold, raise the temptation T (make defecting more attractive); if it's below, lower T or raise S. Clip the values so the matrix stays within a chosen region (for example, between PD and Chicken).
- Log the payoff values to the CSV every update.
- Compare a fixed PD run, a fixed Chicken run and the adaptive teacher on cooperation and return.
- Optional later: a regret-based teacher in the style of UED (PLR or ACCEL), where the teacher scores payoff settings by learning potential.

## Task 4 (optional): sweep across games
Sweep S in [-1, 2] with T, R, P fixed, so the game moves from PD into Chicken. Plot the final cooperation rate against S, and mark where the game changes type (S = P).

## Conventions
- Keep everything in pure JAX, with the environment and training loop jittable. Don't add PyTorch.
- Results go in `runs/<game>_<seed>/`, plots in `plots/`.
- Add a `requirements.txt` and a short `README.md`.

## Background and references
- Leibo et al. 2017, *Multi-agent RL in Sequential Social Dilemmas* (independent DQN agents in Gathering/Wolfpack).
- Melting Pot 2.0 (DeepMind): `*_in_the_Matrix` substrates, the inspiration for this environment and the target for later validation.
- JaxMARL (FLAIR, Oxford): the STORM and Coin Game environments. It's an alternative backend once the custom environment works.
- Gallici et al., *Simplifying Deep Temporal Difference Learning* (PQN). Code: `purejaxql`.
- Dennis et al. 2020 (PAIRED/UED), Samvelyan et al. 2023 (MAESTRO, multi-agent UED), and the Overcooked Generalisation Challenge (UED + multi-agent, `minimax` library).
