#!/usr/bin/env python
"""Per-gate decay rate of the best-setting fraction in doped free-fermion
circuits, for brickwork matchgate blocks and Haar-random Gaussian blocks.

Rate = slope of log(eta_needle - floor) over k <= 8 CZ gates on the
seed-mean trace (floor = mean of the two deepest points), with a percentile
bootstrap over circuit seeds, compared with the degree-chain benchmark
-ln(1 - 2/n).  Reads data/zoo_matchgate{,_haar}_n{N}.json and writes
data/zoo_matchgate_rates.json.
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
N_BOOT = 2000


def rate(M, ks, kmax=8):
    e = M.mean(0)
    sel = [i for i, k in enumerate(ks) if k <= kmax]
    return float(-np.polyfit(np.array(ks)[sel], np.log(e[sel] - e[-2:].mean()), 1)[0])


def main():
    rng = np.random.default_rng(20261223)
    out = []
    for n in (8, 10, 12, 14):
        bench = float(-np.log(1 - 2 / n))
        for blocks, fn in (("brickwork", f"zoo_matchgate_n{n}.json"),
                           ("haar", f"zoo_matchgate_haar_n{n}.json")):
            recs = json.load(open(DATA / fn))
            ks = sorted({r["k"] for r in recs})
            seeds = sorted({r["seed"] for r in recs})
            for a in sorted({r["a"] for r in recs}):
                d = {(r["seed"], r["k"]): r["eta_needle"] for r in recs if r["a"] == a}
                M = np.array([[d[s, k] for k in ks] for s in seeds])
                bs = []
                for _ in range(N_BOOT):
                    with np.errstate(invalid="ignore"):
                        b = rate(M[rng.integers(len(M), size=len(M))], ks)
                    if np.isfinite(b):
                        bs.append(b)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append(dict(n=n, a=a, f=a / n, blocks=blocks, circuits=len(seeds),
                                rate=rate(M, ks), ci_lo=float(lo), ci_hi=float(hi),
                                benchmark=bench, ratio=rate(M, ks) / bench,
                                eta0=float(M[:, 0].mean()), floor=float(M.mean(0)[-2:].mean()),
                                boot_valid=len(bs)))
                r = out[-1]
                print(f"n={n:2d} a={a:2d} {blocks:9s}: {r['rate']:.3f} "
                      f"[{lo:.3f},{hi:.3f}] benchmark {bench:.3f} ratio {r['ratio']:.2f}")
    json.dump(out, open(DATA / "zoo_matchgate_rates.json", "w"), indent=1)
    print("wrote", DATA / "zoo_matchgate_rates.json")


if __name__ == "__main__":
    main()
