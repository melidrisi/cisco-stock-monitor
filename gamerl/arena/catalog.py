"""
Build a verified catalog of strategic 2D/3D games.

For every (mechanic, size, floors, density) design, map seeds are tried until the induced
normal form (simulated) is classified as the mechanic's target game. Accepted games are
exported with their map, induced payoff matrices, equilibria and recorded episodes of every
strategy pair, for the replay viewer.

    python catalog.py                     # default catalog -> catalog.json
    python catalog.py --quick             # small catalog for testing
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from games import MECHANICS
from normal_form import induced_normal_form, classify

SIZES = [  # (label, size, floors, density)
    ("2D small", 9, 1, 0.10),
    ("2D large", 15, 1, 0.15),
    ("3D small", 9, 3, 0.10),
    ("3D large", 13, 4, 0.15),
]


def record_episode(game, a, b):
    game.play(a, b)
    return {"traj": [[list(p) for p in step] for step in game.traj],
            "returns": [round(float(x), 2) for x in game.ret],
            "events": [[t, e] for t, e in game.events]}


def build_one(args):
    mech, label, size, floors, density, n_eval, n_eps, max_tries = args
    cls = MECHANICS[mech]
    tried = []
    for seed in range(max_tries):
        try:
            g = cls(size=size, floors=floors, density=density, seed=seed)
        except RuntimeError:
            continue
        A, B, seA, seB = induced_normal_form(g, n_eval)
        name, eq = classify(A, B)
        tried.append(name)
        if name == cls.family:
            spec = g.spec()
            spec.update({
                "id": f"{mech}-{label.replace(' ', '-')}",
                "label": label, "mechanic": mech, "induced": name, "tries": seed + 1,
                "A": np.round(A, 2).tolist(), "B": np.round(B, 2).tolist(),
                "seA": np.round(seA, 2).tolist(), "seB": np.round(seB, 2).tolist(),
                "nash": [list(e) for e in eq],
                "episodes": {f"{a},{b}": [record_episode(g, a, b) for _ in range(n_eps)]
                             for a in range(len(g.strategies[0])) for b in range(len(g.strategies[1]))},
            })
            return spec, None
    return None, f"{mech} {label}: no matching map in {max_tries} seeds (got {sorted(set(tried))})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="catalog.json")
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-tries", type=int, default=15)
    args = ap.parse_args()
    sizes = SIZES[:1] + SIZES[2:3] if args.quick else SIZES
    jobs = [(m, *s, args.n_eval, args.episodes, args.max_tries) for m in MECHANICS for s in sizes]
    t0 = time.time()
    games, failures = [], []
    with Pool() as pool:
        for spec, err in pool.imap(build_one, jobs):
            if spec:
                games.append(spec)
                print(f"ok   {spec['id']:34s} -> {spec['induced']:20s} (map seed tries: {spec['tries']})", flush=True)
            else:
                failures.append(err)
                print("FAIL", err, flush=True)
    with open(args.out, "w") as f:
        json.dump({"games": games, "failures": failures}, f, separators=(",", ":"))
    print(f"{len(games)} games, {len(failures)} failures, {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
