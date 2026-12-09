"""
Independent Double DQN baseline (one network per player), in JAX/Flax.

Observation: one-hot own position, one-hot opponent position, own/opponent finished flags and
two bits of game state (gates open, etc.). MLP 2x128, Huber loss, Adam, replay buffer, target
network, epsilon-greedy with linear decay. Defaults come from tune_dqn.py (fastest learning
in a 12-config sweep: eps decay 3000 steps, lr 1e-3, target update every 250 steps). Each player treats the other as part of the
environment, as in Leibo et al. (2017).
"""
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax

from envs import N_ACTIONS


class MLP(nn.Module):
    hidden: int = 128

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(N_ACTIONS)(x)


class DQN:
    name = "DQN"

    def __init__(self, seed=0, grid=(7, 7), lr=1e-3, gamma=0.95, buffer=30000, batch=64,
                 eps0=1.0, eps_min=0.05, eps_decay_steps=3000, target_every=250, learn_start=500,
                 hidden=128):
        self.W, self.H = grid
        self.obs_dim = 2 * self.W * self.H + 4
        self.gamma, self.batch = gamma, batch
        self.eps0, self.eps_min, self.eps_decay_steps = eps0, eps_min, eps_decay_steps
        self.target_every, self.learn_start = target_every, learn_start
        self.rng = np.random.default_rng(seed)
        self.net = MLP(hidden)
        self.params = self.net.init(jax.random.PRNGKey(seed), jnp.zeros((self.obs_dim,)))
        self.target = self.params
        self.tx = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(lr))
        self.opt = self.tx.init(self.params)
        n = buffer
        self.S = np.zeros((n, self.obs_dim), np.float32)
        self.S2 = np.zeros((n, self.obs_dim), np.float32)
        self.A = np.zeros(n, np.int32)
        self.R = np.zeros(n, np.float32)
        self.D = np.zeros(n, np.float32)
        self.n, self.i, self.steps = 0, 0, 0
        net, tx, g = self.net, self.tx, gamma

        @jax.jit
        def q(params, x):
            return net.apply(params, x)

        @jax.jit
        def train(params, target, opt, s, a, r, s2, d):
            a2 = jnp.argmax(net.apply(params, s2), -1)                          # Double DQN
            q2 = jnp.take_along_axis(net.apply(target, s2), a2[:, None], -1)[:, 0]
            y = r + g * (1.0 - d) * q2

            def loss(p):
                qa = jnp.take_along_axis(net.apply(p, s), a[:, None], -1)[:, 0]
                return optax.huber_loss(qa, jax.lax.stop_gradient(y)).mean()

            l, grads = jax.value_and_grad(loss)(params)
            upd, opt = tx.update(grads, opt, params)
            return optax.apply_updates(params, upd), opt, l

        self._q, self._train = q, train

    def encode(self, view):
        (x, y), (ox, oy), f, of, extra = view
        v = np.zeros(self.obs_dim, np.float32)
        v[x * self.H + y] = 1.0
        v[self.W * self.H + ox * self.H + oy] = 1.0
        v[-4:] = (f, of, extra & 1, (extra >> 1) & 1)
        return v

    @property
    def eps(self):
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps0 + frac * (self.eps_min - self.eps0)

    def begin_episode(self):
        pass

    def act(self, view):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(np.asarray(self._q(self.params, self.encode(view)))))

    def observe(self, view, a, r, nview, done):
        j = self.i
        self.S[j], self.A[j], self.R[j] = self.encode(view), a, r
        self.S2[j], self.D[j] = self.encode(nview), float(done)
        self.i = (self.i + 1) % len(self.A)
        self.n = min(self.n + 1, len(self.A))
        self.steps += 1
        if self.n >= self.learn_start:
            idx = self.rng.integers(self.n, size=self.batch)
            self.params, self.opt, _ = self._train(self.params, self.target, self.opt, self.S[idx], self.A[idx],
                                                   self.R[idx], self.S2[idx], self.D[idx])
        if self.steps % self.target_every == 0:
            self.target = self.params

    def end_episode(self, *args):
        pass
