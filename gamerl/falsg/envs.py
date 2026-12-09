"""
Two-player grid stochastic games whose episode outcomes reduce to classical 2x2 games.
One episode = one iteration of the repeated stochastic game.

The original papers do not give exact layouts, so these are reconstructions that
keep the same game-theoretic structure:

GatePD (stochastic Prisoner's Dilemma, after Elidrisi et al. 2014)
    7x6 grid. P0 starts at (0,0), P1 at (6,0).
    Shared gate A at (3,0): 3 steps from both starts ("defect" shortcut).
    Private gates C0 at (0,5) and C1 at (6,5): 5 steps away ("cooperate").
    Reward +10 at a gate, -1 per step. Whoever enters A first closes every
    gate, so the other player is locked out. If both enter A on the same step,
    they share it and get +4 each.
    Deterministic payoffs: R = 5 (both C), T = 7, S = -3, P = 1 (both A).

IntersectionChicken (stochastic Chicken)
    7x7 grid. P0 drives (0,3) -> (6,3) and P1 drives (3,0) -> (3,6), crossing at (3,3).
    Reward +10 at the goal, -1 per step. A crash (same cell, or swapping cells)
    costs -10 and ends the episode. Going straight takes 6 steps, yielding one
    step takes 7, and a detour takes 8.
    Deterministic payoffs: go vs yield = (4, 3); both go = crash (-13, -13).
    This is an anti-coordination game: the best response to "go" is "yield"
    and the best response to "yield" is "go".

Moves slip (become STAY) with probability `slip`, which makes the games stochastic.
"""
import numpy as np

UP, DOWN, LEFT, RIGHT, STAY = range(5)
N_ACTIONS = 5
MOVES = np.array([[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]])


def path_summary(start, traj):
    """[2*ux, 2*uy, 1.5*hold]: unit direction from the start to the furthest point reached
    (route / gate) and the number of steps held at the start before moving (waiting / yielding)."""
    start = tuple(start)
    pts = [start] + [tuple(p) for p in traj]
    d = [abs(p[0] - start[0]) + abs(p[1] - start[1]) for p in pts]
    k = int(np.argmax(d))
    hold = next((i for i, p in enumerate(pts[1:]) if p != start), len(pts) - 1)
    if d[k] == 0:
        return np.array([0.0, 0.0, 1.5 * hold])
    ux, uy = (pts[k][0] - start[0]) / d[k], (pts[k][1] - start[1]) / d[k]
    return np.array([2 * ux, 2 * uy, 1.5 * hold])


class GridSG:
    W = H = 7
    starts = ((0, 0), (0, 0))
    max_steps = 20
    step_cost = 1.0
    payoff_labels = {}

    def __init__(self, slip=0.2, seed=None):
        self.slip = slip
        self.rng = np.random.default_rng(seed)

    # ---- generic loop -------------------------------------------------------
    def reset(self):
        self.pos = [tuple(s) for s in self.starts]
        self.fin = [False, False]
        self.t = 0
        self.ret = np.zeros(2)
        self.traj = [[], []]          # positions after each step
        self._reset_extra()
        return self.view(0), self.view(1)

    def _move(self, i, a):
        if self.fin[i]:
            return self.pos[i]
        if a != STAY and self.rng.random() < self.slip:
            a = STAY
        x, y = self.pos[i]
        dx, dy = MOVES[a]
        return (int(np.clip(x + dx, 0, self.W - 1)), int(np.clip(y + dy, 0, self.H - 1)))

    def step(self, actions):
        old = list(self.pos)
        new = [self._move(0, actions[0]), self._move(1, actions[1])]
        r = np.zeros(2)
        for i in range(2):
            if not self.fin[i]:
                r[i] -= self.step_cost
        self.pos = new
        self.t += 1
        r += self._resolve(old, new)
        if self.t >= self.max_steps:
            self.fin = [True, True]
        for i in range(2):
            self.traj[i].append(self.pos[i])
        self.ret += r
        done = all(self.fin)
        return (self.view(0), self.view(1)), r, done

    def view(self, i):
        """Agent i's observation: own pos, opp pos, finished flags, extra state."""
        j = 1 - i
        return (self.pos[i], self.pos[j], self.fin[i], self.fin[j], self._extra())

    def path_features(self, i, horizon=None):
        """Strategy-level summary of player i's path in this episode (see path_summary)."""
        return path_summary(self.starts[i], self.traj[i])

    def path_info(self, i):
        """Observable path facts: steps spent still at the start, furthest cell, final cell."""
        st = tuple(self.starts[i])
        pts = [tuple(p) for p in self.traj[i]]
        lead = next((k for k, p in enumerate(pts) if p != st), len(pts))
        far = max([st] + pts, key=lambda c: abs(c[0] - st[0]) + abs(c[1] - st[1]))
        return {"lead": lead, "far": far, "final": pts[-1] if pts else st}

    def _reset_extra(self):
        pass

    def _extra(self):
        return 0

    def _resolve(self, old, new):
        raise NotImplementedError


class GatePD(GridSG):
    W, H = 7, 6
    starts = ((0, 0), (6, 0))
    A = (3, 0)
    C = ((0, 5), (6, 5))
    name = "gate_pd"

    def _reset_extra(self):
        self.open_A = True
        self.open_C = True

    def _extra(self):
        return int(self.open_A) * 2 + int(self.open_C)

    def _resolve(self, old, new):
        r = np.zeros(2)
        active = [i for i in range(2) if not self.fin[i]]
        at_A = [i for i in active if self.open_A and new[i] == self.A]
        at_C = [i for i in active if self.open_C and new[i] == self.C[i]]
        for i in at_C:
            r[i] += 10.0
            self.fin[i] = True
        if len(at_A) == 2:
            r += 4.0
            self.fin = [True, True]
        elif len(at_A) == 1:
            r[at_A[0]] += 10.0
            self.fin[at_A[0]] = True
        if at_A:
            self.open_A = False
            self.open_C = False
            for i in range(2):          # whoever is still out is locked out
                self.fin[i] = True
        return r


class IntersectionChicken(GridSG):
    W, H = 7, 7
    starts = ((0, 3), (3, 0))
    goals = ((6, 3), (3, 6))
    name = "intersection_chicken"

    def _resolve(self, old, new):
        r = np.zeros(2)
        both_active = not self.fin[0] and not self.fin[1]
        crash = both_active and (new[0] == new[1] or (new[0] == old[1] and new[1] == old[0]))
        if crash:
            r -= 10.0
            self.fin = [True, True]
            return r
        for i in range(2):
            if not self.fin[i] and new[i] == self.goals[i]:
                r[i] += 10.0
                self.fin[i] = True
        return r


GAMES = {"gate_pd": GatePD, "chicken": IntersectionChicken}
