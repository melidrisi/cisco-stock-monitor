"""
2D / 3D grid worlds with walls and stairs, plus BFS shortest-path utilities.

Cells are tuples: (x, y) in 2D, (x, y, z) in 3D, where z is the floor.
Actions: 0 STAY, 1 NORTH (+y), 2 SOUTH (-y), 3 WEST (-x), 4 EAST (+x), and in 3D also
5 UP (+z) and 6 DOWN (-z). Vertical moves are only possible between two stair cells
in the same (x, y) column.
"""
from collections import deque

import numpy as np

STAY, NORTH, SOUTH, WEST, EAST, UP, DOWN = range(7)
MOVES2 = [(0, 0), (0, 1), (0, -1), (-1, 0), (1, 0)]
MOVES3 = [(0, 0, 0), (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, -1)]


class Grid:
    def __init__(self, shape, walls=(), stairs=()):
        self.shape = tuple(int(s) for s in shape)
        self.dim = len(self.shape)
        assert self.dim in (2, 3)
        self.walls = set(walls)
        self.stairs = set(stairs)
        self.moves = MOVES2 if self.dim == 2 else MOVES3
        self.n_actions = len(self.moves)
        self._dist_cache = {}

    # ---- basic geometry ------------------------------------------------------
    def inside(self, c):
        return all(0 <= c[i] < self.shape[i] for i in range(self.dim))

    def free(self, c):
        return self.inside(c) and c not in self.walls

    def cells(self):
        if self.dim == 2:
            return [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        return [(x, y, z) for z in range(self.shape[2]) for x in range(self.shape[0]) for y in range(self.shape[1])]

    def free_cells(self):
        return [c for c in self.cells() if c not in self.walls]

    def move(self, c, a):
        d = self.moves[a]
        n = tuple(c[i] + d[i] for i in range(self.dim))
        if not self.free(n):
            return c
        if self.dim == 3 and d[2] != 0 and not (c in self.stairs and n in self.stairs):
            return c
        return n

    def neighbors(self, c):
        for a in range(1, self.n_actions):
            n = self.move(c, a)
            if n != c:
                yield a, n

    # ---- shortest paths --------------------------------------------------------
    def dist_to(self, targets):
        """BFS distances from every reachable cell to the nearest cell in `targets`.
        Moves are reversible, so a BFS outward from the targets gives distances to them."""
        key = frozenset(targets)
        if key in self._dist_cache:
            return self._dist_cache[key]
        dist = {t: 0 for t in targets if self.free(t)}
        q = deque(dist)
        while q:
            c = q.popleft()
            for _, n in self.neighbors(c):
                if n not in dist:
                    dist[n] = dist[c] + 1
                    q.append(n)
        self._dist_cache[key] = dist
        return dist

    def distance(self, a, targets):
        return self.dist_to(targets).get(a, np.inf)

    def step_toward(self, c, targets, rng=None):
        """An action that decreases the distance to `targets` (random tie-break), or STAY."""
        dist = self.dist_to(targets)
        here = dist.get(c, np.inf)
        best = [a for a, n in self.neighbors(c) if dist.get(n, np.inf) < here]
        if not best:
            return STAY
        return int(best[0] if rng is None else best[rng.integers(len(best))])

    def connected(self, sources, targets):
        dist = self.dist_to(targets)
        return all(s in dist for s in sources)

    def invalidate(self):
        self._dist_cache.clear()
