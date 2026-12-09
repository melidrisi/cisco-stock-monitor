"""
Induced normal form of a spatial game, and classification of 2x2 games.

induced_normal_form(game, n) simulates every pair of canonical strategies n times and returns
mean payoffs A (row player = P0) and B (column player = P1), indexed [P0 strategy, P1 strategy],
plus standard errors.

classify(A, B) names a 2x2 game. For symmetric-type dilemmas, strategy 0 is C and 1 is D, and
each player's payoffs from its own point of view are R = (C,C), S = (C,D), T = (D,C), P = (D,D):

  Prisoner's Dilemma   T > R > P > S
  Chicken              T > R > S > P
  Stag Hunt            R > T >= P > S      (T and P may tie)
  Deadlock             T > P > R > S
  Harmony              R > T and S > P     (cooperating is dominant)

If both players have the same pattern, that is the game's name. Otherwise the pure Nash
equilibria decide:
  no pure equilibrium and (nearly) constant-sum   Matching Pennies
  two pure equilibria, players prefer different   Battle of the Sexes
  two pure equilibria, players prefer the same    Coordination
Comparisons use a tolerance so that simulation noise does not decide the class.
"""
import numpy as np


def induced_normal_form(game, n=200):
    k0, k1 = len(game.strategies[0]), len(game.strategies[1])
    A, B = np.zeros((k0, k1)), np.zeros((k0, k1))
    seA, seB = np.zeros((k0, k1)), np.zeros((k0, k1))
    for a in range(k0):
        for b in range(k1):
            R = np.array([game.play(a, b) for _ in range(n)])
            A[a, b], B[a, b] = R.mean(0)
            seA[a, b], seB[a, b] = R.std(0) / np.sqrt(n)
    return A, B, seA, seB


def _pattern(X, tol):
    """X is a player's own-perspective matrix: rows = own strategy, cols = other's strategy."""
    R, S, T, P = X[0, 0], X[0, 1], X[1, 0], X[1, 1]
    gt = lambda a, b: a > b + tol
    ge = lambda a, b: a > b - tol
    if gt(T, R) and gt(R, P) and gt(P, S):
        return "Prisoner's Dilemma"
    if gt(T, R) and gt(R, S) and gt(S, P):
        return "Chicken"
    if gt(R, T) and ge(T, P) and gt(P, S) and gt(R, P):
        return "Stag Hunt"
    if gt(T, P) and gt(P, R) and gt(R, S):
        return "Deadlock"
    if gt(R, T) and gt(S, P):
        return "Harmony"
    return None


def pure_nash(A, B, tol=0.0):
    eq = []
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] >= A[:, j].max() - tol and B[i, j] >= B[i, :].max() - tol:
                eq.append((i, j))
    return eq


def classify(A, B, tol=0.5):
    p0 = _pattern(A, tol)
    p1 = _pattern(B.T, tol)
    eq = pure_nash(A, B)
    if p0 and p0 == p1:
        return p0, eq
    sums = A + B
    if not eq and np.ptp(sums) < 2 * tol + 1e-9:
        return "Matching Pennies", eq
    if len(eq) == 2:
        (i1, j1), (i2, j2) = eq
        pref0 = np.sign(A[i1, j1] - A[i2, j2])
        pref1 = np.sign(B[i1, j1] - B[i2, j2])
        if pref0 * pref1 < 0:
            return "Battle of the Sexes", eq
        return "Coordination", eq
    if p0 or p1:
        return f"Asymmetric ({p0 or '?'} / {p1 or '?'})", eq
    return "Other", eq
