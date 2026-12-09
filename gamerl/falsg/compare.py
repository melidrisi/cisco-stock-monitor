"""
Speed-of-learning comparison: FAL-SG vs independent DQN (and tabular Q as a reference).

    python compare.py --iters 2000 --seeds 2          # small run
    python compare.py --iters 5000 --seeds 10         # full run

Metrics per run (rolling window of 100 iterations):
  stabilize   first iteration after which BOTH players' rolling averages stay within +-1 of
              their final level (mean of the last 300 iterations) for the rest of the run
  good        first iteration at which the rolling average reaches the efficient outcome:
              gate_pd: both players >= 3.0 (mutual cooperation pays about 3.7)
              chicken: combined payoff >= -1 (no crashes; one goes, the other yields)
  final       mean payoff per player over the last 300 iterations, and their sum (welfare)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from run_experiments import play

MATCHUPS = [("FAL-SG", "FAL-SG"), ("DQN", "DQN"), ("FAL-SG", "DQN"), ("Q", "Q")]
W = 100


def rolling(x, w=W):
    c = np.cumsum(np.insert(x, 0, 0.0, axis=0), axis=0)
    return (c[w:] - c[:-w]) / w           # entry k = mean of iterations k .. k+w-1


def metrics(game, R):
    roll = rolling(R)
    final = R[-300:].mean(0)
    inside = (np.abs(roll - final) <= 1.0).all(1)
    bad = np.flatnonzero(~inside)
    stab = 0 if len(bad) == 0 else (bad[-1] + 1 if bad[-1] + 1 < len(inside) else None)
    if game == "gate_pd":
        ok = (roll >= 3.0).all(1)
    else:
        ok = roll.sum(1) >= -1.0
    hit = np.flatnonzero(ok)
    to_iter = lambda k: None if k is None else int(k + W)    # iteration at which the window ends
    return {"stabilize": to_iter(stab), "good": to_iter(hit[0]) if len(hit) else None,
            "final": [round(float(v), 2) for v in final], "welfare": round(float(final.sum()), 2)}


def job(args):
    game, a, b, iters, seed = args
    t0 = time.time()
    R, _ = play(game, a, b, iters, seed)
    return (game, a, b, seed), R, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=["gate_pd", "chicken"])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="../results/compare")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(g, a, b, args.iters, s) for g in args.games for (a, b) in MATCHUPS for s in range(args.seeds)]
    rows = []
    with Pool() as pool:
        for (g, a, b, s), R, dt in pool.imap_unordered(job, jobs):
            np.save(os.path.join(args.out, f"{g}__{a}_vs_{b}__s{s}.npy"), R)
            m = metrics(g, R)
            rows.append({"game": g, "A": a, "B": b, "seed": s, "secs": round(dt), **m})
            print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
