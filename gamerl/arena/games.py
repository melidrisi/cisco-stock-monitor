"""
Strategic 2D / 3D grid games whose outcomes induce classical 2x2 normal-form games.

Every game has two players, simultaneous moves, slip noise (a move fails with probability
`slip`), a step cost, and a small set of canonical strategies per player (routes through
named zones). Simulating each pair of canonical strategies gives the induced normal form
(see normal_form.py); catalog.py only keeps maps whose induced game matches the target.

Mechanics (target game):
  GateDilemma      Prisoner's Dilemma   shared shortcut gate vs private gate; whoever takes the
                                        shortcut first closes every gate, locking the other out
  OneLaneBridge    Chicken              one-lane bridge vs long detour; head-on = crash.
                                        In 3D: a shared one-lane stairwell vs far staircases
  StagHunt         Stag Hunt            the stag needs both hunters at once; a hare is a sure
                                        small reward, and taking one scares the stag away
  MeetingPoint     Battle of the Sexes  meet at one of two points; each player prefers a different
                   / Coordination       one (BoS), or both prefer the same one (Coordination)
  HideAndSeek      Matching Pennies     hider picks one of two spots, seeker picks one to search

Scaling: `size` (grid side), `floors` (1 = 2D, >= 2 = 3D with stairs between floors) and
`density` (random interior walls, always keeping every zone reachable) make games larger and
harder to solve. Strategy index 0 is the "cooperative" action (C) where that applies.
"""
from typing import NamedTuple

import numpy as np

from grid import Grid, STAY


class Strategy(NamedTuple):
    name: str
    route: tuple          # zone names to visit in order; the last one is the destination
    wait: int = 0         # steps to hold at the start before moving


class ArenaGame:
    family = "?"
    title = "?"
    blurb = ""

    def __init__(self, size=9, floors=1, density=0.1, slip=0.1, seed=0, step_cost=1.0, **params):
        self.size, self.floors, self.density = int(size), int(floors), float(density)
        self.slip, self.step_cost, self.seed = slip, step_cost, seed
        self.dim = 2 if self.floors == 1 else 3
        self.params = params
        self.rng = np.random.default_rng(seed + 10_007)      # dynamics noise
        self.zones, self.zone_style = {}, {}
        self.fixed_walls = set()
        self._build(np.random.default_rng(seed))
        self.max_steps = int(3 * self._longest_route() + 10)

    # ---------------------------------------------------------------- map helpers
    def c(self, x, y, z=0):
        x, y = int(np.clip(x, 0, self.size - 1)), int(np.clip(y, 0, self.size - 1))
        return (x, y) if self.dim == 2 else (x, y, int(np.clip(z, 0, self.floors - 1)))

    @property
    def shape(self):
        return (self.size, self.size) if self.dim == 2 else (self.size, self.size, self.floors)

    def add_zone(self, name, cells, color, label=None):
        self.zones[name] = set(cells)
        self.zone_style[name] = {"color": color, "label": label or name}

    def stair_columns(self, cols):
        if self.dim == 2:
            return set()
        return {(x, y, z) for (x, y) in cols for z in range(self.floors)}

    def make_grid(self, rng, stairs=(), keep=()):
        """Fixed walls + random interior walls at `density`, retried until every zone is
        reachable from both starts."""
        keep = set(keep) | set(self.starts) | set(stairs) | {c for z in self.zones.values() for c in z}
        base = Grid(self.shape, self.fixed_walls, stairs)
        cand = [c for c in base.free_cells() if c not in keep]
        n = int(self.density * len(cand))
        for _ in range(200):
            walls = set(self.fixed_walls)
            if n:
                idx = rng.choice(len(cand), size=n, replace=False)
                walls |= {cand[i] for i in idx}
            g = Grid(self.shape, walls, stairs)
            if all(g.connected(self.starts, z) for z in self.zones.values()):
                self.grid = g
                return g
            n = int(n * 0.9)
        raise RuntimeError("could not build a connected map")

    def d(self, i, zone):
        return self.grid.distance(self.starts[i], self.zones[zone])

    def _longest_route(self):
        worst = 0
        for i in range(2):
            for s in self.strategies[i]:
                pos, total = self.starts[i], s.wait
                for z in s.route:
                    dist = self.grid.dist_to(self.zones[z])
                    total += dist[pos]
                    pos = min(self.zones[z], key=lambda c: self.grid.distance(pos, {c}))
                worst = max(worst, total)
        return worst

    # ---------------------------------------------------------------- dynamics
    def reset(self):
        self.pos = list(self.starts)
        self.fin = [False, False]
        self.t = 0
        self.ret = np.zeros(2)
        self.traj = [tuple(self.pos)]
        self.events = []
        self._reset_extra()
        return self.view(0), self.view(1)

    def step(self, actions):
        old = list(self.pos)
        new = []
        for i in range(2):
            a = int(actions[i])
            if self.fin[i]:
                new.append(old[i])
                continue
            if a != STAY and self.rng.random() < self.slip:
                a = STAY
            new.append(self.grid.move(old[i], a))
        r = np.array([0.0 if self.fin[i] else -self.step_cost for i in range(2)])
        self.pos = new
        self.t += 1
        r += self._resolve(old, new)
        if self.t >= self.max_steps and not all(self.fin):
            self.event("timeout")
            self.fin = [True, True]
        self.ret += r
        self.traj.append(tuple(self.pos))
        return (self.view(0), self.view(1)), r, all(self.fin)

    def view(self, i):
        return (self.pos[i], self.pos[1 - i], self.fin[i], self.fin[1 - i], self._extra())

    def event(self, text):
        self.events.append((self.t, text))

    def finish(self, i):
        self.fin[i] = True

    def in_zone(self, i, zone, pos=None):
        return (pos or self.pos)[i] in self.zones[zone]

    def _reset_extra(self):
        pass

    def _extra(self):
        return 0

    def _resolve(self, old, new):
        raise NotImplementedError

    # ---------------------------------------------------------------- scripted strategies
    def policy(self, i, s):
        strat = self.strategies[i][s]
        state = {"leg": 0}

        def act(view, t):
            if t == 0:
                state["leg"] = 0
            if t < strat.wait:
                return STAY
            pos = view[0]
            while state["leg"] < len(strat.route) - 1 and pos in self.zones[strat.route[state["leg"]]]:
                state["leg"] += 1
            return self.grid.step_toward(pos, self.zones[strat.route[state["leg"]]], self.rng)
        return act

    def play(self, s0, s1):
        pols = [self.policy(0, s0), self.policy(1, s1)]
        views = self.reset()
        done = False
        while not done:
            acts = [STAY if views[i][2] else pols[i](views[i], self.t) for i in range(2)]
            views, _, done = self.step(acts)
        return self.ret.copy()

    # ---------------------------------------------------------------- viewer export
    def spec(self):
        return {
            "title": self.title, "family": self.family, "blurb": self.blurb,
            "dim": self.dim, "shape": list(self.shape), "size": self.size, "floors": self.floors,
            "density": self.density, "slip": self.slip, "seed": self.seed, "max_steps": self.max_steps,
            "walls": sorted(map(list, self.grid.walls)), "stairs": sorted(map(list, self.grid.stairs)),
            "zones": {k: {"cells": sorted(map(list, v)), **self.zone_style[k]} for k, v in self.zones.items()},
            "starts": [list(s) for s in self.starts],
            "strategies": [[s.name for s in self.strategies[i]] for i in range(2)],
        }


# =============================================================================
class GateDilemma(ArenaGame):
    family = "Prisoner's Dilemma"
    title = "Gate Dilemma"
    blurb = ("Each player can use its own far gate (C) or race to the shared shortcut gate (D). "
             "Whoever enters the shortcut first closes every gate; arriving together means sharing it.")

    def _build(self, rng):
        S, F = self.size, self.floors
        top = F - 1
        self.starts = [self.c(0, 0, 0), self.c(S - 1, 0, 0)]
        self.add_zone("shared", [self.c(S // 2, 0, 0)], "#e4572e", "shortcut")
        self.add_zone("gate0", [self.c(0, S - 1, top)], "#2e86de", "gate A")
        self.add_zone("gate1", [self.c(S - 1, S - 1, top)], "#17a589", "gate B")
        stairs = self.stair_columns([(1, S // 2), (S - 2, S // 2)])
        self.make_grid(rng, stairs)
        dP = max(self.d(0, "gate0"), self.d(1, "gate1"))
        self.R_gate = 2.0 * dP + 4.0
        self.R_share = self.params.get("share", 0.4) * self.R_gate
        self.strategies = [
            [Strategy("own gate (C)", ("gate0",)), Strategy("shortcut (D)", ("shared",))],
            [Strategy("own gate (C)", ("gate1",)), Strategy("shortcut (D)", ("shared",))],
        ]

    def _reset_extra(self):
        self.open = True

    def _extra(self):
        return int(self.open)

    def _resolve(self, old, new):
        r = np.zeros(2)
        if not self.open:
            return r
        act = [i for i in range(2) if not self.fin[i]]
        at_own = [i for i in act if new[i] in self.zones[f"gate{i}"]]
        at_sh = [i for i in act if new[i] in self.zones["shared"]]
        for i in at_own:
            r[i] += self.R_gate
            self.finish(i)
            self.event(f"P{i} through own gate")
        if len(at_sh) == 2:
            r += self.R_share
            self.fin = [True, True]
            self.event("both reach the shortcut: shared")
        elif len(at_sh) == 1:
            i = at_sh[0]
            r[i] += self.R_gate
            self.finish(i)
            self.event(f"P{i} takes the shortcut: all gates close")
        if at_sh:
            self.open = False
            for j in range(2):
                if not self.fin[j]:
                    self.event(f"P{j} locked out")
                self.fin[j] = True
        return r


class GateDeadlock(GateDilemma):
    family = "Deadlock"
    title = "Gate Deadlock"
    blurb = ("Like the Gate Dilemma, but the shortcut is generous when shared, so mutual "
             "defection is also what both players prefer.")

    def _build(self, rng):
        self.params.setdefault("share", 0.97)
        super()._build(rng)


# =============================================================================
class OneLaneBridge(ArenaGame):
    family = "Chicken"
    title = "One-Lane Bridge"
    blurb = ("Players cross in opposite directions. The one-lane crossing in the middle is short, "
             "but if both use it they crash head-on. The detours are long. First to arrive gets a bonus.")

    def _build(self, rng):
        S, F = self.size, self.floors
        m = S // 2
        if self.dim == 2:
            # a river (3 rows of wall) with a one-lane bridge in the middle and detour gaps at the edges
            rows = range(m - 1, m + 2)
            for y in rows:
                for x in range(S):
                    if x not in (0, m, S - 1):
                        self.fixed_walls.add((x, y))
            self.starts = [(m - 1, 0), (m + 1, S - 1)]
            self.add_zone("goal0", [(m - 1, S - 1)], "#2e86de", "goal A")
            self.add_zone("goal1", [(m + 1, 0)], "#17a589", "goal B")
            self.add_zone("bridge", [(m, y) for y in rows], "#e4572e", "one-lane bridge")
            self.add_zone("detour_l", [(0, y) for y in rows], "#aab7b8", "detour")
            self.add_zone("detour_r", [(S - 1, y) for y in rows], "#aab7b8", "detour")
            # waypoints on the far side of each crossing, so a route really crosses there
            way = {"bridge0": (m, m + 1), "bridge1": (m, m - 1), "detour0": (0, m + 1), "detour1": (S - 1, m - 1)}
            stairs = set()
            keep = {(x, y) for x in (0, m, S - 1) for y in range(S)}
        else:
            # 3D stairwell: a shared one-lane central staircase vs private staircases in far corners
            top = F - 1
            self.starts = [(m, m - 2, 0), (m, m + 2, top)]
            self.add_zone("goal0", [(m + 2, m, top)], "#2e86de", "goal A (top)")
            self.add_zone("goal1", [(m - 2, m, 0)], "#17a589", "goal B (bottom)")
            self.add_zone("bridge", [(m, m, z) for z in range(F)], "#e4572e", "shared stairwell")
            self.add_zone("detour_l", [(0, 0, z) for z in range(F)], "#aab7b8", "stairs A")
            self.add_zone("detour_r", [(S - 1, S - 1, z) for z in range(F)], "#aab7b8", "stairs B")
            way = {"bridge0": (m, m, top), "bridge1": (m, m, 0), "detour0": (0, 0, top), "detour1": (S - 1, S - 1, 0)}
            stairs = self.stair_columns([(m, m), (0, 0), (S - 1, S - 1)])
            keep = {(m, m + dy, z) for dy in (-2, -1, 1, 2) for z in range(F)} | \
                   {(m + dx, m, z) for dx in (-2, -1, 1, 2) for z in range(F)}
        for k, c in way.items():
            self.zones[k] = {c}
            self.zone_style[k] = {"color": None, "label": k, "hidden": True}
        self.make_grid(rng, stairs, keep)
        dd = max(self.d(0, "goal0"), self.d(1, "goal1"))
        self.R_goal = 2.0 * dd + 6.0
        self.bonus = 6.0
        self.crash = self.R_goal
        self.strategies = [
            [Strategy("detour (swerve)", ("detour0", "goal0")), Strategy("bridge (dare)", ("bridge0", "goal0"))],
            [Strategy("detour (swerve)", ("detour1", "goal1")), Strategy("bridge (dare)", ("bridge1", "goal1"))],
        ]

    def _reset_extra(self):
        self.first = None

    def _resolve(self, old, new):
        r = np.zeros(2)
        if not self.fin[0] and not self.fin[1]:
            if new[0] == new[1] or (new[0] == old[1] and new[1] == old[0]):
                r -= self.crash
                self.fin = [True, True]
                self.event("head-on crash")
                return r
        arrived = [i for i in range(2) if not self.fin[i] and new[i] in self.zones[f"goal{i}"]]
        for i in arrived:
            r[i] += self.R_goal
            if self.first is None:
                r[i] += self.bonus / len(arrived)
            self.finish(i)
            self.event(f"P{i} arrives")
        if arrived and self.first is None:
            self.first = arrived
        return r


# =============================================================================
class StagHunt(ArenaGame):
    family = "Stag Hunt"
    title = "Stag Hunt"
    blurb = ("A big reward if both hunters stand at the stag together; a hare nearby is a sure small "
             "reward, but taking one scares the stag away.")

    def _build(self, rng):
        S, F = self.size, self.floors
        m = S // 2
        top = F - 1
        self.starts = [self.c(0, m, 0), self.c(S - 1, m, 0)]
        self.add_zone("hare0", [self.c(0, m - 2, 0)], "#a3cb38", "hare")
        self.add_zone("hare1", [self.c(S - 1, m - 2, 0)], "#a3cb38", "hare")
        self.add_zone("stag", [self.c(m, S - 1, top)], "#8e44ad", "stag")
        stairs = self.stair_columns([(1, S - 2), (S - 2, S - 2)])
        self.make_grid(rng, stairs)
        ds = max(self.d(0, "stag"), self.d(1, "stag"))
        dh = max(self.d(0, "hare0"), self.d(1, "hare1"))
        self.R_hare = dh + 4.0
        self.R_stag = 2.0 * ds + 8.0
        self.strategies = [
            [Strategy("stag (C)", ("stag",)), Strategy("hare (D)", ("hare0",))],
            [Strategy("stag (C)", ("stag",)), Strategy("hare (D)", ("hare1",))],
        ]

    def _reset_extra(self):
        self.stag_here = True

    def _extra(self):
        return int(self.stag_here)

    def _resolve(self, old, new):
        r = np.zeros(2)
        act = [i for i in range(2) if not self.fin[i]]
        if self.stag_here and len(act) == 2 and all(new[i] in self.zones["stag"] for i in range(2)):
            r += self.R_stag
            self.fin = [True, True]
            self.event("stag caught together")
            return r
        for i in act:
            if new[i] in self.zones[f"hare{i}"]:
                r[i] += self.R_hare
                self.finish(i)
                self.event(f"P{i} takes a hare")
                if self.stag_here:
                    self.stag_here = False
                    self.event("the stag runs away")
        for i in act:
            if not self.fin[i] and not self.stag_here and new[i] in self.zones["stag"]:
                self.finish(i)
                self.event(f"P{i} finds the stag gone")
        return r


# =============================================================================
class MeetingPoint(ArenaGame):
    family = "Battle of the Sexes"
    title = "Meeting Point"
    blurb = ("Players earn a reward only if they meet at the same point. Each prefers a different "
             "point (and it is closer to them). Going to different points earns nothing.")

    def _build(self, rng):
        S, F = self.size, self.floors
        m = S // 2
        top = F - 1
        coord = self.params.get("coordination", False)
        self.starts = [self.c(0, m, 0), self.c(S - 1, m, 0)]
        if coord:
            self.add_zone("A", [self.c(m, S - 1, top)], "#f39c12", "meet: plaza")
            self.add_zone("B", [self.c(m, 0, top)], "#5dade2", "meet: park")
        else:
            self.add_zone("A", [self.c(S // 4, S - 1, top)], "#2e86de", "meet A (P0 likes)")
            self.add_zone("B", [self.c(S - 1 - S // 4, S - 1, top)], "#17a589", "meet B (P1 likes)")
        stairs = self.stair_columns([(m, m), (1, 1), (S - 2, S - 2)])
        self.make_grid(rng, stairs)
        D = max(self.d(i, z) for i in range(2) for z in ("A", "B"))
        hi, lo = 2.0 * D + 10.0, D + 5.0
        if coord:
            self.pay = {"A": (hi, hi), "B": (lo, lo)}
        else:
            self.pay = {"A": (hi, lo), "B": (lo, hi)}
        self.strategies = [
            [Strategy("go A", ("A",)), Strategy("go B", ("B",))],
            [Strategy("go A", ("A",)), Strategy("go B", ("B",))],
        ]

    def _resolve(self, old, new):
        r = np.zeros(2)
        if any(self.fin):
            return r
        where = [next((z for z in ("A", "B") if new[i] in self.zones[z]), None) for i in range(2)]
        if where[0] and where[0] == where[1]:
            r += np.array(self.pay[where[0]])
            self.fin = [True, True]
            self.event(f"meet at {where[0]}")
        elif where[0] and where[1]:
            self.fin = [True, True]
            self.event("waiting at different points: no meeting")
        return r


class CoordinationPoint(MeetingPoint):
    family = "Coordination"
    title = "Coordination Point"
    blurb = ("Meet at the same point to earn a reward; both prefer the plaza, but meeting "
             "anywhere beats missing each other.")

    def _build(self, rng):
        self.params.setdefault("coordination", True)
        super()._build(rng)


# =============================================================================
class HideAndSeek(ArenaGame):
    family = "Matching Pennies"
    title = "Hide and Seek"
    blurb = ("P0 hides in one of two spots, P1 searches one. Finding the hider wins for the seeker; "
             "searching the empty spot wins for the hider. Zero-sum, so there is no pure equilibrium.")

    def __init__(self, *a, **kw):
        kw.setdefault("step_cost", 0.0)
        super().__init__(*a, **kw)

    def _build(self, rng):
        S, F = self.size, self.floors
        m = S // 2
        top = F - 1
        self.starts = [self.c(m, S - 2, top // 2 if F > 2 else 0), self.c(m, 0, 0)]
        self.add_zone("H1", [self.c(0, S - 1, top)], "#c0392b", "spot 1")
        self.add_zone("H2", [self.c(S - 1, S - 1, 0)], "#7d3c98", "spot 2")
        stairs = self.stair_columns([(m, S - 2), (1, S - 1), (m, 1), (S - 2, 1)])
        self.make_grid(rng, stairs)
        self.R = 10.0
        self.strategies = [
            [Strategy("hide at 1", ("H1",)), Strategy("hide at 2", ("H2",))],
            [Strategy("search 1", ("H1",)), Strategy("search 2", ("H2",))],
        ]

    def _resolve(self, old, new):
        r = np.zeros(2)
        if self.fin[1]:
            return r
        spot = next((z for z in ("H1", "H2") if new[1] in self.zones[z]), None)
        if spot:
            found = new[0] in self.zones[spot]
            r += np.array([-self.R, self.R]) if found else np.array([self.R, -self.R])
            self.fin = [True, True]
            self.event("hider found" if found else "seeker searched the empty spot")
        return r


MECHANICS = {cls.__name__: cls for cls in
             (GateDilemma, GateDeadlock, OneLaneBridge, StagHunt, MeetingPoint, CoordinationPoint, HideAndSeek)}
