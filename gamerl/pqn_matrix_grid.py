"""
Independent PQN agents in a STORM-style "matrix game in a gridworld" (pure JAX).

Two agents walk around an 8x8 grid collecting COOPERATE coins and DEFECT coins.
Their inventory defines a mixed strategy (e.g. 1 coop + 3 defect -> 25% cooperate).
When the agents are adjacent, both hold at least one coin, and either one presses
INTERACT, each receives the expected payoff of the underlying 2x2 matrix game. Then
their inventories are emptied and they respawn at random cells. Each agent can see
the other's inventory, which allows reputation-like reasoning.

Learning: each agent is an independent PQN learner (Gallici et al., "Simplifying
Deep Temporal Difference Learning"): no replay buffer, no target network,
LayerNorm MLP, Peng's Q(lambda) targets, many vectorized envs.

The payoff matrix is an ARGUMENT to the jitted update, so an adaptive "teacher"
can change it between updates without recompiling (see TEACHER HOOK in main()).

Install & run:
    pip install -U jax flax optax          # for GPU: pip install -U "jax[cuda12]" flax optax
    python pqn_matrix_grid.py --game pd
    python pqn_matrix_grid.py --game chicken --total-steps 20000000
    python pqn_matrix_grid.py --game stag

Writes metrics_<game>.csv (env steps, epsilon, loss, return per agent,
interactions per episode, cooperation rate per agent).
"""

import argparse
import csv
import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax

# ----------------------------------------------------------------------------
# Games: row-player payoff A[my_action, their_action], 0 = cooperate, 1 = defect
# ----------------------------------------------------------------------------
GAMES = {
    "pd":      [[3.0, 0.0], [5.0, 1.0]],  # T > R > P > S
    "chicken": [[3.0, 1.0], [4.0, 0.0]],  # T > R > S > P  (hawk-dove / snowdrift)
    "stag":    [[4.0, 0.0], [3.0, 2.0]],  # R > T >= P > S  (cooperate = hunt stag)
    "coord":   [[2.0, 0.0], [0.0, 1.0]],  # pure coordination
}

# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
GRID = 8
N_COINS = 8                      # first half cooperate coins, second half defect coins
T_MAX = 100                      # episode length
N_ACTIONS = 6                    # stay, up, down, left, right, interact
INTERACT = 5
COIN_TYPE = np.array([0] * (N_COINS // 2) + [1] * (N_COINS // 2))
MOVES = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=jnp.int32)
OBS_DIM = GRID * GRID * 4 + 5


class EnvState(NamedTuple):
    pos: jnp.ndarray        # (2, 2) int  agent positions
    inv: jnp.ndarray        # (2, 2) float  [n_coop, n_defect] held by each agent
    coin_pos: jnp.ndarray   # (N_COINS, 2) int
    t: jnp.ndarray          # () int


def _rand_cells(key, n):
    return jax.random.randint(key, (n, 2), 0, GRID, dtype=jnp.int32)


def env_reset(key):
    k1, k2 = jax.random.split(key)
    return EnvState(
        pos=_rand_cells(k1, 2),
        inv=jnp.zeros((2, 2), jnp.float32),
        coin_pos=_rand_cells(k2, N_COINS),
        t=jnp.array(0, jnp.int32),
    )


def get_obs(state):
    """Per-agent observation (2, OBS_DIM): planes [self, other, coop coins, defect coins]
    plus own inventory, other's inventory, and normalized time."""
    def plane(cells):
        return jnp.zeros((GRID, GRID), jnp.float32).at[cells[:, 0], cells[:, 1]].add(1.0)

    coop = plane(state.coin_pos[: N_COINS // 2])
    defect = plane(state.coin_pos[N_COINS // 2:])
    a0 = plane(state.pos[:1])
    a1 = plane(state.pos[1:])
    inv = jnp.minimum(state.inv, 5.0) / 5.0
    tt = jnp.array([state.t / T_MAX], jnp.float32)

    def one(me, other, inv_me, inv_other):
        img = jnp.stack([me, other, coop, defect], -1).reshape(-1)
        return jnp.concatenate([img, inv_me, inv_other, tt])

    return jnp.stack([one(a0, a1, inv[0], inv[1]), one(a1, a0, inv[1], inv[0])])


def env_step(key, state, actions, payoff):
    """actions: (2,) int. payoff: (2, 2) row-player matrix. Auto-resets at T_MAX."""
    k_coin, k_resp, k_reset = jax.random.split(key, 3)

    # move
    pos = jnp.clip(state.pos + MOVES[actions], 0, GRID - 1)

    # collect coins (both agents on the same coin both collect it)
    on = jnp.all(pos[:, None, :] == state.coin_pos[None, :, :], axis=-1)       # (2, C)
    gained = on.astype(jnp.float32) @ jax.nn.one_hot(COIN_TYPE, 2)             # (2, 2)
    inv = state.inv + gained
    collected = on.any(0)                                                      # (C,)
    coin_pos = jnp.where(collected[:, None], _rand_cells(k_coin, N_COINS), state.coin_pos)

    # interaction -> expected payoff of the matrix game under inventory mixed strategies
    ready = inv.sum(-1) > 0
    adjacent = jnp.abs(pos[0] - pos[1]).sum() <= 1
    interact = (actions == INTERACT).any() & ready.all() & adjacent
    p = inv / jnp.maximum(inv.sum(-1, keepdims=True), 1e-8)                    # (2, 2)
    r0 = p[0] @ payoff @ p[1]
    r1 = p[1] @ payoff @ p[0]
    reward = jnp.where(interact, jnp.stack([r0, r1]), 0.0)

    # after an interaction: empty inventories and respawn both agents
    inv = jnp.where(interact, 0.0, inv)
    pos = jnp.where(interact, _rand_cells(k_resp, 2), pos)

    t = state.t + 1
    done = t >= T_MAX
    new_state = EnvState(pos, inv, coin_pos, t)
    new_state = jax.tree_util.tree_map(
        lambda a, b: jnp.where(done, a, b), env_reset(k_reset), new_state)

    info = {"interact": interact.astype(jnp.float32), "p_coop": p[:, 0]}
    return get_obs(new_state), new_state, reward, done.astype(jnp.float32), info


# ----------------------------------------------------------------------------
# PQN agent
# ----------------------------------------------------------------------------
class QNet(nn.Module):
    n_actions: int = N_ACTIONS
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.Dense(self.hidden)(x)
            x = nn.LayerNorm()(x)
            x = nn.relu(x)
        return nn.Dense(self.n_actions)(x)


class Transition(NamedTuple):
    obs: jnp.ndarray      # (E, 2, D)
    action: jnp.ndarray   # (E, 2)
    reward: jnp.ndarray   # (E, 2)
    done: jnp.ndarray     # (E,)
    q: jnp.ndarray        # (E, 2, A)
    info: dict


def make_train(cfg):
    net = QNet()
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    E, S = cfg.num_envs, cfg.num_steps
    B = E * S
    assert B % cfg.num_minibatches == 0

    # Independent agents: params stacked on a leading axis of size 2,
    # vmapped over the agent axis (-2) of the observations.
    def qapply(params, obs):
        return jax.vmap(net.apply, in_axes=(0, -2), out_axes=-2)(params, obs)

    def init(key):
        k_net, k_env, key = jax.random.split(key, 3)
        params = jax.vmap(lambda k: net.init(k, jnp.zeros((OBS_DIM,))))(jax.random.split(k_net, 2))
        opt_state = jax.vmap(tx.init)(params)
        env_state = jax.vmap(env_reset)(jax.random.split(k_env, E))
        obs = jax.vmap(get_obs)(env_state)
        return (params, opt_state, env_state, obs, key)

    @jax.jit
    def update(runner, payoff, eps):
        params, opt_state, env_state, obs, key = runner

        # ---- 1. collect a rollout with epsilon-greedy exploration
        def rollout_step(carry, _):
            env_state, obs, key = carry
            key, k_explore, k_rand, k_env = jax.random.split(key, 4)
            q = qapply(params, obs)                                        # (E, 2, A)
            greedy = q.argmax(-1)
            random_a = jax.random.randint(k_rand, greedy.shape, 0, N_ACTIONS)
            explore = jax.random.uniform(k_explore, greedy.shape) < eps
            action = jnp.where(explore, random_a, greedy)
            next_obs, env_state, reward, done, info = jax.vmap(
                env_step, in_axes=(0, 0, 0, None))(jax.random.split(k_env, E), env_state, action, payoff)
            return (env_state, next_obs, key), Transition(obs, action, reward, done, q, info)

        (env_state, obs, key), traj = jax.lax.scan(rollout_step, (env_state, obs, key), None, S)

        # ---- 2. Peng's Q(lambda) targets, computed backwards through the rollout
        #   G_t = r_t + gamma (1 - d_t) [ (1 - lambda) max_a Q(s_{t+1}) + lambda G_{t+1} ]
        last_q = qapply(params, obs).max(-1)                               # (E, 2)

        def target_step(carry, tr):
            g_next, q_next = carry
            d = tr.done[..., None]
            g = tr.reward + cfg.gamma * (1.0 - d) * ((1.0 - cfg.lam) * q_next + cfg.lam * g_next)
            return (g, tr.q.max(-1)), g

        _, targets = jax.lax.scan(target_step, (last_q, last_q), traj, reverse=True)

        # ---- 3. a few epochs of minibatch regression onto the targets
        batch = {
            "obs": traj.obs.reshape(B, 2, OBS_DIM),
            "action": traj.action.reshape(B, 2),
            "target": targets.reshape(B, 2),
        }

        def mb_step(carry, mb):
            params, opt_state = carry

            def loss_fn(p):
                q = qapply(p, mb["obs"])                                    # (b, 2, A)
                chosen = jnp.take_along_axis(q, mb["action"][..., None], -1).squeeze(-1)
                # summed over agents -> each agent's params get only its own gradient
                return 0.5 * jnp.mean(jnp.sum((chosen - mb["target"]) ** 2, -1))

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = jax.vmap(tx.update)(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), loss

        def epoch(carry, k):
            perm = jax.random.permutation(k, B)
            mbs = jax.tree_util.tree_map(
                lambda x: x[perm].reshape(cfg.num_minibatches, -1, *x.shape[1:]), batch)
            carry, losses = jax.lax.scan(mb_step, carry, mbs)
            return carry, losses.mean()

        key, k_ep = jax.random.split(key)
        (params, opt_state), losses = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(k_ep, cfg.num_epochs))

        # ---- 4. metrics
        inter = traj.info["interact"]                                       # (S, E)
        n_inter = inter.sum()
        metrics = {
            "loss": losses.mean(),
            "return": traj.reward.mean((0, 1)) * T_MAX,                     # per-agent episode return
            "interactions_per_ep": inter.mean() * T_MAX,
            "coop_rate": (traj.info["p_coop"] * inter[..., None]).sum((0, 1)) / jnp.maximum(n_inter, 1.0),
        }
        return (params, opt_state, env_state, obs, key), metrics

    return init, update


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=list(GAMES), default="pd")
    ap.add_argument("--total-steps", type=float, default=1e7, help="env steps (per env copy summed)")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--num-epochs", type=int, default=2)
    ap.add_argument("--num-minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.65)
    ap.add_argument("--max-grad-norm", type=float, default=10.0)
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-decay-frac", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()

    print(f"JAX devices: {jax.devices()}")
    init, update = make_train(cfg)
    runner = init(jax.random.PRNGKey(cfg.seed))
    payoff = jnp.array(GAMES[cfg.game], jnp.float32)

    steps_per_update = cfg.num_envs * cfg.num_steps
    num_updates = int(cfg.total_steps // steps_per_update)
    decay_updates = max(1, int(cfg.eps_decay_frac * num_updates))

    out = open(f"metrics_{cfg.game}.csv", "w", newline="")
    writer = csv.writer(out)
    writer.writerow(["env_steps", "eps", "loss", "return_a0", "return_a1",
                     "interactions_per_ep", "coop_a0", "coop_a1"])

    t0 = time.time()
    for u in range(num_updates):
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * u / decay_updates)

        # TEACHER HOOK: an adaptive environment goes here. E.g. move the payoff
        # matrix along T/R/P/S based on recent cooperation, crossing PD <-> chicken.
        # payoff = teacher(payoff, metrics)
        runner, metrics = update(runner, payoff, jnp.float32(eps))

        if u % cfg.log_every == 0 or u == num_updates - 1:
            m = jax.device_get(metrics)
            steps = (u + 1) * steps_per_update
            writer.writerow([steps, eps, float(m["loss"]), *map(float, m["return"]),
                             float(m["interactions_per_ep"]), *map(float, m["coop_rate"])])
            out.flush()
            print(f"[{cfg.game}] steps {steps:>10,} | eps {eps:.2f} | loss {float(m['loss']):.3f} | "
                  f"return {m['return'][0]:.2f}/{m['return'][1]:.2f} | "
                  f"interact/ep {float(m['interactions_per_ep']):.2f} | "
                  f"coop {m['coop_rate'][0]:.2f}/{m['coop_rate'][1]:.2f} | "
                  f"{steps / (time.time() - t0):,.0f} sps")
    out.close()


if __name__ == "__main__":
    main()
