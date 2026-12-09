"""
Agents for repeated stochastic games:

  FALSG      Fast Adaptive Learner for Stochastic Games (Elidrisi, Johnson, Gini & Crandall, AAMAS 2014)
  QLearner   tabular Q-learning on the joint state (baseline)
  WoLFPHC    tabular WoLF policy hill-climbing (baseline; Bowling & Veloso 2002)

Every agent implements:
  begin_episode()
  act(view) -> action
  end_episode(my_feat, opp_feat, my_return, opp_return)
  observe(view, action, reward, next_view, done)  (per-step learning; optional)

FAL-SG pipeline (one decision per episode, i.e. per iteration of the repeated game):
  1. Explore: an optimistic Q-learner generates diverse paths.
  2. Abstract: GMM clustering (model selected by BIC) of each player's paths. Each
     cluster is an abstract strategy, i.e. a row/column of the meta-game. The
     empirical returns of each cluster pair fill the meta-game payoff matrices.
  3. Predict: an ensemble of ELPH predictors forecasts the opponent's next
     abstract strategy. A Jensen-Shannon drift detector adds a new expert
     whenever the opponent appears to change.
  4. Reason: teach a targetable pair, fall back to maximin when predictions are
     unreliable, keep the targetable pair when the opponent is predicted to
     comply, and otherwise best-respond to the prediction.
  5. Act: execute the chosen abstract strategy through a per-cluster state->action
     policy distilled from that cluster's paths (majority vote), which maps the
     meta-game decision back onto grid actions.

Parameter values marked [default] are not given in the papers and were chosen here.
"""
from collections import Counter, defaultdict
from itertools import combinations
import warnings

import numpy as np
from scipy.optimize import linprog
from sklearn.mixture import GaussianMixture

from envs import N_ACTIONS, MOVES, STAY

warnings.filterwarnings("ignore", category=UserWarning)


def state_key(view):
    return view  # views are hashable tuples


def compact_key(view):
    """Own position + clipped relative opponent position + flags. Much smaller than the full
    joint state, so tabular baselines can learn within a few thousand episodes."""
    (x, y), (ox, oy), f, of, extra = view
    return (x, y, int(np.clip(ox - x, -2, 2)), int(np.clip(oy - y, -2, 2)), f, of, extra)


# =============================================================================
# Baselines
# =============================================================================
class QLearner:
    """Tabular Q-learning. State: own position, opponent position relative to own (clipped
    to +-2), finished flags and game flags (see compact_key)."""
    name = "Q"

    def __init__(self, seed=0, alpha=0.1, gamma=0.95, eps0=0.2, eps_min=0.01, eps_decay=0.998, q_init=0.0,
                 key_fn=compact_key):
        self.rng = np.random.default_rng(seed)
        self.key = key_fn
        self.alpha, self.gamma = alpha, gamma
        self.eps, self.eps_min, self.eps_decay = eps0, eps_min, eps_decay
        self.Q = defaultdict(lambda: np.full(N_ACTIONS, q_init))

    def begin_episode(self):
        pass

    def act(self, view):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(N_ACTIONS))
        q = self.Q[self.key(view)]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def observe(self, view, a, r, nview, done):
        target = r if done else r + self.gamma * self.Q[self.key(nview)].max()
        q = self.Q[self.key(view)]
        q[a] += self.alpha * (target - q[a])

    def end_episode(self, *args):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


class WoLFPHC:
    name = "WoLF-PHC"

    def __init__(self, seed=0, alpha=0.1, gamma=0.95, d_win=0.01, d_lose=0.04, eps=0.05, q_init=0.0):
        self.rng = np.random.default_rng(seed)
        self.alpha, self.gamma, self.d_win, self.d_lose, self.eps = alpha, gamma, d_win, d_lose, eps
        self.Q = defaultdict(lambda: np.full(N_ACTIONS, q_init))
        self.pi = defaultdict(lambda: np.full(N_ACTIONS, 1.0 / N_ACTIONS))
        self.avg = defaultdict(lambda: np.full(N_ACTIONS, 1.0 / N_ACTIONS))
        self.n = defaultdict(int)

    def begin_episode(self):
        pass

    def act(self, view):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(N_ACTIONS))
        p = self.pi[compact_key(view)]
        return int(self.rng.choice(N_ACTIONS, p=p / p.sum()))

    def observe(self, view, a, r, nview, done):
        s = compact_key(view)
        target = r if done else r + self.gamma * self.Q[compact_key(nview)].max()
        q, pi, avg = self.Q[s], self.pi[s], self.avg[s]
        q[a] += self.alpha * (target - q[a])
        self.n[s] += 1
        avg += (pi - avg) / self.n[s]
        delta = self.d_win if pi @ q > avg @ q else self.d_lose
        best = int(np.argmax(q))
        dec = np.minimum(pi, delta / (N_ACTIONS - 1))
        dec[best] = 0.0
        pi -= dec
        pi[best] += dec.sum()

    def end_episode(self, *args):
        pass


# =============================================================================
# ELPH predictor (Jensen et al. 2005) and an ensemble with drift detection
# =============================================================================
class ELPH:
    """ELPH: Entropy Learned Pruned Hypothesis space, as specified in Jensen, Boley, Gini &
    Schrater, "Rapid On-line Temporal Sequence Prediction by an Adaptive Agent", AAMAS 2005.

    - Short-term memory (STM): FIFO of the n most recent observations (n = 7 in the paper).
      Items keep their lag relative to the current event; no other time information.
    - Hypotheses: every NON-EMPTY subset of the STM (2^n - 1 = 127 for n = 7), each a rule
      "subset => next event" with a prediction-set of (event, count) pairs.
    - Update: for each subset of the current STM, add the observed event to its prediction-set
      (create the hypothesis if absent; add the event if new; otherwise increment its count).
    - Pruning: a hypothesis whose prediction-set entropy
          H = -sum_i (c_i/c_tot) log2(c_i/c_tot)
      exceeds H_thresh is inconsistent and removed (H_thresh = 1.0 in the paper's
      non-stationary experiments). No other decay or forgetting.
    - Prediction: among hypotheses matching the current STM, choose the one with the lowest
      reliable entropy
          H_rel = -sum_i [c_i/(c_tot+1)] log2[c_i/(c_tot+1)] - [1/(c_tot+1)] log2[1/(c_tot+1)]
      (one hypothetical "something else" observation, so a rule seen once scores 1, not 0)
      and predict the most frequent event in its prediction-set.
    - Order: predict from the current STM, then observe the event and update.

    Two parallel streams, as in the paper's rock-paper-scissors agent: the opponent's own past
    actions, and my past actions (to detect an opponent that reacts to me). Both predict the
    opponent's next action, and the prediction from the stream whose best hypothesis has the
    lower H_rel is used.

    Not specified in the paper, chosen here: ties in H_rel are broken by larger c_tot, then by
    stream order; ties between events by the lowest action index; with no matching hypothesis,
    the prediction is None.
    """

    def __init__(self, n=7, h_thresh=1.0, streams=("opp", "me")):
        self.n, self.h_thresh, self.streams = n, h_thresh, streams
        self.space = {s: {} for s in streams}          # pattern -> Counter(event -> count)
        self.last_hrel = None

    def _stm(self, hist, stream):
        idx = 1 if stream == "opp" else 0
        recent = hist[-self.n:]
        return [(len(recent) - i, step[idx]) for i, step in enumerate(recent)]   # (lag, value)

    @staticmethod
    def _patterns(stm):
        out = []
        for r in range(1, len(stm) + 1):
            out.extend(combinations(stm, r))
        return out

    @staticmethod
    def entropy(c):
        tot = sum(c.values())
        p = np.fromiter(c.values(), float) / tot
        return float(-(p * np.log2(p)).sum())

    @staticmethod
    def reliable_entropy(c):
        tot = sum(c.values())
        p = np.fromiter(c.values(), float) / (tot + 1)
        q = 1.0 / (tot + 1)
        return float(-(p * np.log2(p)).sum() - q * np.log2(q))

    def predict(self, hist):
        best_key, best_pred = None, None
        for si, stream in enumerate(self.streams):
            space = self.space[stream]
            for pat in self._patterns(self._stm(hist, stream)):
                c = space.get(pat)
                if not c:
                    continue
                key = (self.reliable_entropy(c), -sum(c.values()), si)
                if best_key is None or key < best_key:
                    top = max(c.values())
                    best_key, best_pred = key, min(e for e, k in c.items() if k == top)
        self.last_hrel = None if best_key is None else best_key[0]
        return best_pred

    def update(self, hist, actual):
        for stream in self.streams:
            space = self.space[stream]
            for pat in self._patterns(self._stm(hist, stream)):
                c = space.get(pat)
                if c is None:
                    space[pat] = Counter({actual: 1})
                    continue
                c[actual] += 1
                if self.entropy(c) > self.h_thresh:
                    del space[pat]                      # inconsistent hypothesis: prune

    def size(self):
        return sum(len(v) for v in self.space.values())


def jsd(p, q):
    p, q = np.asarray(p, float) + 1e-9, np.asarray(q, float) + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum()


class ELPHEnsemble:
    """Weighted-majority ensemble of ELPH experts. When the JSD between the opponent's
    recent and older action distributions exceeds delta, a new expert is added that
    starts learning from the current time step. Old experts are kept."""

    def __init__(self, beta=0.5, gamma=0.2, delta=0.35, short=10, long=40, cooldown=20, **elph_kw):
        assert beta + 2 * gamma < 1      # condition of the mistake bound in the paper
        self.beta, self.gamma, self.delta = beta, gamma, delta              # [default]
        self.short, self.long, self.cooldown = short, long, cooldown        # [default]
        self.elph_kw = elph_kw
        self.reset()

    def reset(self):
        self.experts = [[ELPH(**self.elph_kw), 1.0, 0]]   # [model, weight, start index]
        self.last_drift = -10**9
        self.n_drifts = 0

    def predict(self, hist):
        votes = defaultdict(float)
        for model, w, start in self.experts:
            p = model.predict(hist[start:])
            if p is not None:
                votes[p] += w
        return max(votes, key=votes.get) if votes else None

    def update(self, hist, actual, n_opp_actions):
        t = len(hist)
        for e in self.experts:
            model, w, start = e
            p = model.predict(hist[start:])
            if p is not None and p != actual:
                e[1] *= self.beta
            model.update(hist[start:], actual)
        tot = sum(e[1] for e in self.experts)
        for e in self.experts:
            e[1] /= tot
        # drift detection on the opponent's action distribution
        opp = [o for _, o in hist] + [actual]
        if len(opp) >= self.short + self.long and t - self.last_drift > self.cooldown:
            recent = np.bincount(opp[-self.short:], minlength=n_opp_actions)
            older = np.bincount(opp[-(self.short + self.long):-self.short], minlength=n_opp_actions)
            if jsd(recent, older) > self.delta:
                self.experts.append([ELPH(**self.elph_kw), self.gamma, t + 1 - self.short])
                tot = sum(e[1] for e in self.experts)
                for e in self.experts:
                    e[1] /= tot
                self.last_drift = t
                self.n_drifts += 1


# =============================================================================
# Meta-game utilities
# =============================================================================
def maximin(M):
    """Mixed maximin strategy for the row player of payoff matrix M (rows = own actions)."""
    nr, nc = M.shape
    c = np.zeros(nr + 1)
    c[-1] = -1.0
    A_ub = np.hstack([-M.T, np.ones((nc, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(nc),
                  A_eq=np.hstack([np.ones((1, nr)), np.zeros((1, 1))]), b_eq=[1.0],
                  bounds=[(0, 1)] * nr + [(None, None)], method="highs")
    if not res.success:
        i = int(np.argmax(M.min(1)))
        x = np.zeros(nr)
        x[i] = 1.0
        return x, float(M[i].min())
    x = np.clip(res.x[:nr], 0, None)
    return x / x.sum(), float(res.x[-1])


class PathAbstraction:
    """Clusters one player's path features with a GMM, choosing K by BIC."""

    def __init__(self, max_k=6, seed=0):
        self.max_k, self.seed = max_k, seed      # [default] MAXK
        self.gmm = None

    def fit(self, X):
        X = np.asarray(X)
        best, best_bic = None, np.inf
        for k in range(1, min(self.max_k, len(np.unique(X, axis=0))) + 1):
            g = GaussianMixture(k, covariance_type="diag", reg_covar=0.05, random_state=self.seed, n_init=2)
            g.fit(X)
            bic = g.bic(X)
            if bic < best_bic:
                best, best_bic = g, bic
        self.gmm = best
        return self

    @property
    def k(self):
        return self.gmm.n_components

    def label(self, X):
        return self.gmm.predict(np.atleast_2d(X))


# =============================================================================
# FAL-SG
# =============================================================================
class FALSG:
    name = "FAL-SG"

    def __init__(self, seed=0, n_explore=200, n_teach=20, refit_every=100, sigma=0.4,
                 acc_decay=0.9, meta_eps=0.03, max_k=6, horizon=5, grid=(7, 7), p_wait=0.4, window=100000, n_discover=80,
                 n_refits=3, meta_eps_decay=0.995, pair_margin=0.15):
        self.rng = np.random.default_rng(seed)
        self.grid, self.p_wait, self.window, self.n_discover = grid, p_wait, window, n_discover
        self.n_refits, self.meta_eps_decay, self.pair_margin = n_refits, meta_eps_decay, pair_margin   # [default]                                           # [default]
        self.n_explore, self.n_teach, self.refit_every = n_explore, n_teach, refit_every  # [default]
        self.sigma, self.acc_decay, self.meta_eps = sigma, acc_decay, meta_eps            # [default]
        self.horizon = horizon
        # optimistic Q-learner over the agent's own position (+ gate state) drives exploration
        self.explorer = QLearner(seed=seed, alpha=0.3, eps0=0.15, eps_decay=1.0, q_init=10.0,
                                 key_fn=lambda v: (v[0], v[4]))
        self.my_abs = PathAbstraction(max_k, seed)
        self.opp_abs = PathAbstraction(max_k, seed + 1)
        self.predictor = ELPHEnsemble()
        self.tiebreak = self.rng.random(64) * 1e-3   # agent-specific symmetry breaking
        # experience
        self.my_feats, self.opp_feats, self.my_ret, self.opp_ret = [], [], [], []
        self.paths = []          # per episode: list of (view, action) for this agent
        self.episode = 0
        self.ready = False
        self.acc = 0.5
        self.mode = "explore"
        self.log = []
        self.waypoint = None
        self.goal_cells = set()
        self.visits = Counter()
        self.fidelity = []
        self.path_info = []
        self.exec_flags = []
        self.opp_info = []

    # ---------------- abstraction ----------------
    def _refit(self):
        w = slice(max(0, len(self.my_feats) - self.window), None)
        self.my_abs.fit(self.my_feats[w])
        self.opp_abs.fit(self.opp_feats[w])
        self.pair = None
        g_my = list(self.my_abs.label(self.my_feats))
        g_opp = list(self.opp_abs.label(self.opp_feats))
        self._merge_clusters(g_my, g_opp)
        self._build_meta()
        # rebuild the predictor on relabeled history
        self.hist = list(zip(self.my_lab, self.opp_lab))
        self.predictor.reset()
        # exploration episodes are not strategic play: learn opponent patterns only after them
        start = max(self.n_explore, len(self.hist) - 300)
        for t in range(start, len(self.hist)):
            self.predictor.update(self.hist[start:t], self.hist[t][1], self.opp_k)
        self.ready = True

    def _build_meta(self):
        """Meta-game payoffs. Episodes in which I executed an abstract strategy are the evidence;
        exploration episodes only act as a weak prior (weight w0) for each cell. Cells with no
        data at all get the average of their row and column valuation estimates."""
        km, ko = self.my_k, self.opp_k
        self._S = np.zeros((2, 2, km, ko))     # [exec/prior, player, a, b] sums
        self._N = np.zeros((2, km, ko))
        for a, b, r1, r2, ex in zip(self.my_lab, self.opp_lab, self.my_ret, self.opp_ret, self.exec_flags):
            self._add(a, b, r1, r2, ex)
        self._fill()

    def _add(self, a, b, r1, r2, executed):
        t = 0 if executed else 1
        self._S[t, 0, a, b] += r1
        self._S[t, 1, a, b] += r2
        self._N[t, a, b] += 1

    def _fill(self, w0=2.0):
        Ne, Np = self._N
        prior_w = np.minimum(Np, w0)
        with np.errstate(invalid="ignore", divide="ignore"):
            prior_mean = self._S[1] / Np
            num = self._S[0] + np.nan_to_num(prior_mean) * prior_w
            M = num / (Ne + prior_w)                       # shape (2, km, ko)
        seen = (Ne + prior_w) > 0
        for p in range(2):
            Mp = M[p]
            row = np.array([Mp[i][seen[i]].mean() if seen[i].any() else np.nan for i in range(Mp.shape[0])])
            col = np.array([Mp[:, j][seen[:, j]].mean() if seen[:, j].any() else np.nan for j in range(Mp.shape[1])])
            for i in range(Mp.shape[0]):
                for j in range(Mp.shape[1]):
                    if not seen[i, j]:
                        Mp[i, j] = np.nanmean([row[i], col[j]])
        self.M1, self.M2 = np.nan_to_num(M[0]), np.nan_to_num(M[1])
        self._solve()

    def _solve(self):
        self.x_mm, self.sv1 = maximin(self.M1)
        _, self.sv2 = maximin(self.M2.T)
        # targetable pairs: both players do better than their security values
        surplus = (self.M1 - self.sv1).clip(0) * (self.M2 - self.sv2).clip(0)
        surplus = surplus + self.tiebreak[: surplus.size].reshape(surplus.shape) * (surplus > 0)
        if (surplus > 0).any():
            best = np.unravel_index(int(np.argmax(surplus)), surplus.shape)
            cur = getattr(self, "pair", None)
            keep = (cur is not None and cur[0] < surplus.shape[0] and cur[1] < surplus.shape[1]
                    and surplus[cur] > 0 and surplus[cur] >= (1 - self.pair_margin) * surplus[best])
            self.pair = cur if keep else best      # hysteresis: switch only for a clearly better pair
        else:
            self.pair = None

    def _merge_clusters(self, g_my, g_opp):
        """GMM clusters that imply the same behaviour are merged into one abstract strategy.
        Mine: (median intended waits at start, typical terminal cell) -> an executable plan.
        Opponent's: (median steps still at start, most common furthest cell)."""
        def plan_of(labels, infos, rets, wait_key, cell_fn):
            K = max(labels) + 1 if labels else 0
            plans = []
            for k in range(K):
                idx = [i for i, l in enumerate(labels) if l == k]
                if not idx:
                    plans.append(None)
                    continue
                w = int(np.median([infos[i][wait_key] for i in idx]))
                plans.append((w, cell_fn(idx)))
            uniq = sorted({p for p in plans if p is not None}, key=str)
            gmap = {k: uniq.index(p) for k, p in enumerate(plans) if p is not None}
            return uniq, gmap

        def my_cell(idx):
            good = Counter(self.path_info[i]["final"] for i in idx if self.my_ret[i] > 0)
            far = Counter(self.path_info[i]["far"] for i in idx)
            return (good or far).most_common(1)[0][0]

        def opp_cell(idx):
            return Counter(self.opp_info[i]["far"] for i in idx).most_common(1)[0][0]

        self.plans, self.my_map = plan_of(g_my, self.path_info, self.my_ret, "waits", my_cell)
        self.opp_plans, self.opp_map = plan_of(g_opp, self.opp_info, self.opp_ret, "lead", opp_cell)
        self.my_lab = [self.my_map[g] for g in g_my]
        self.opp_lab = [self.opp_map[g] for g in g_opp]
        self.my_k, self.opp_k = len(self.plans), len(self.opp_plans)

    # ---------------- decision per episode ----------------
    def begin_episode(self):
        self.cur_path = []
        if self.episode < self.n_explore or not self.ready:
            self.mode, self.choice = "explore", None
            # diversified exploration: head for a random waypoint first, then let the
            # optimistic Q-learner finish the episode [deviation: the paper uses plain Q-learning]
            # phase 1 (discovery): random waypoint, then the optimistic Q-learner
            # phase 2 (coverage): go to a uniformly chosen discovered goal cell
            discovery = self.episode < self.n_discover or not self.goal_cells
            self.waypoint, self.explore_goal = None, None
            if discovery:   # novelty: waypoint among the least-visited cells
                cells = [(x, y) for x in range(self.grid[0]) for y in range(self.grid[1])]
                v = np.array([self.visits[c] for c in cells])
                cand = [c for c, n in zip(cells, v) if n == v.min()]
                self.waypoint = cand[int(self.rng.integers(len(cand)))]
            else:
                cells = sorted(self.goal_cells)
                self.explore_goal = cells[int(self.rng.integers(len(cells)))]
            self.n_wait = int(self.rng.integers(1, 4)) if self.rng.random() < self.p_wait else 0
            return
        pred = self.predictor.predict(self.hist)
        self.pred = pred
        teaching = self.episode < self.n_explore + self.n_teach
        meta_eps = self.meta_eps * self.meta_eps_decay ** max(0, self.episode - self.n_explore)
        if self.rng.random() < meta_eps:
            self.mode, self.choice = "meta-explore", int(self.rng.integers(self.my_k))
        elif teaching and self.pair is not None:
            self.mode, self.choice = "teach", int(self.pair[0])
        elif self.acc < self.sigma or pred is None:
            self.mode, self.choice = "maximin", int(self.rng.choice(len(self.x_mm), p=self.x_mm))
        elif self.pair is not None and self.M1[self.pair[0], pred] > self.sv1:
            # the predicted opponent strategy is compatible with my half of the targetable pair:
            # play my best response among actions that keep BOTH players above security
            ok = [a for a in range(self.my_k) if self.M1[a, pred] > self.sv1 and self.M2[a, pred] > self.sv2]
            a = max(ok, key=lambda a: self.M1[a, pred]) if ok else int(self.pair[0])
            self.mode, self.choice = "cooperate", int(a)
        else:
            self.mode, self.choice = "best-response", int(np.argmax(self.M1[:, pred]))

    def act(self, view):
        self.visits[view[0]] += 1
        if self.choice is None:
            if self.waypoint is not None and view[0] == self.waypoint:
                self.waypoint = None
            if len(self.cur_path) < self.n_wait:
                a = STAY                                   # deliberate waits at the start (yielding)
            elif self.waypoint is not None:
                a = self._toward(view[0], self.waypoint)
            elif self.explore_goal is not None:
                a = self._toward(view[0], self.explore_goal)   # a cell where it was rewarded before
            else:
                a = self.explorer.act(view)
                if self.goal_cells and self.rng.random() < 0.3:   # occasionally finish at a known goal
                    g = min(self.goal_cells, key=lambda c: abs(c[0] - view[0][0]) + abs(c[1] - view[0][1]))
                    a = self._toward(view[0], g)
        else:
            a = self._abstract_action(view)
        self.cur_path.append((view, a))
        return a

    def _abstract_action(self, view):
        n_wait, tgt = self.plans[self.choice]
        if len(self.cur_path) < n_wait or tgt is None:
            return STAY
        return self._toward(view[0], tgt)

    def _toward(self, pos, tgt):
        d = np.array(tgt) - np.array(pos)
        if not d.any():
            return STAY
        options = [m for m in range(4) if np.abs(d - MOVES[m]).sum() < np.abs(d).sum()]
        return int(self.rng.choice(options))

    def observe(self, view, a, r, nview, done):
        if self.choice is None:
            self.explorer.observe(view, a, r, nview, done)

    def end_episode(self, my_feat, opp_feat, my_ret, opp_ret, my_final=None, opp_info=None):
        if my_final is not None and my_ret > 0:
            self.goal_cells.add(tuple(my_final))
        self.exec_flags.append(self.choice is not None)
        self.my_feats.append(my_feat)
        self.opp_feats.append(opp_feat)
        self.my_ret.append(my_ret)
        self.opp_ret.append(opp_ret)
        self.paths.append(self.cur_path)
        acts = [a for _, a in self.cur_path]
        lead = next((i for i, a in enumerate(acts) if a != STAY), len(acts))
        cells = [v[0][0] for v in self.cur_path] + ([tuple(my_final)] if my_final is not None else [])
        st = cells[0] if cells else (0, 0)
        far = max(cells, key=lambda c: abs(c[0] - st[0]) + abs(c[1] - st[1])) if cells else st
        self.path_info.append({"waits": lead, "far": far, "final": cells[-1] if cells else st})
        self.opp_info.append(opp_info or {"lead": 0, "far": None, "final": None})
        self.episode += 1
        since = self.episode - self.n_explore
        if since >= 0 and since % self.refit_every == 0 and since // self.refit_every < self.n_refits:
            self._refit()          # a few refits during burn-in, then the abstraction is frozen
        elif self.ready:
            m = self.my_map[int(self.my_abs.label(my_feat)[0])]
            o = self.opp_map[int(self.opp_abs.label(opp_feat)[0])]
            if self.choice is not None:
                self.fidelity.append(int(m == self.choice))
            self.my_lab.append(m)
            self.opp_lab.append(o)
            if self.mode != "explore":
                correct = float(self.pred == o)
                self.acc = self.acc_decay * self.acc + (1 - self.acc_decay) * correct
            self.predictor.update(self.hist, o, self.opp_k)
            self.hist.append((m, o))
            self._update_meta_cell(m, o, my_ret, opp_ret, self.choice is not None)
        self.log.append(self.mode)

    def _update_meta_cell(self, a, b, r1, r2, executed):
        self._add(a, b, r1, r2, executed)
        if self.episode % 5 == 0:
            self._fill()


AGENTS = {"FAL-SG": FALSG, "Q": QLearner, "WoLF-PHC": WoLFPHC}

try:                                  # deep RL baseline (needs jax, flax, optax)
    from dqn import DQN
    AGENTS["DQN"] = DQN
except ImportError:
    pass
