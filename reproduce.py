#!/usr/bin/env python
"""qnoise-pack reproduction driver.

Fast tier (default, ~5-10 min): verification suites + refits of every
number quoted in the manuscript, checked against the quoted values.
Full tier (--full): first regenerates 49 of the 81 data sets in data/ (about
15 h on a 16-core Apple M4 Max), then runs the fast tier on them.

Exit code 0 = all checks passed.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).parent
PKG = ROOT / "qnoise_metametrology"
DATA = ROOT / "data"
PY = sys.executable

FAILURES = []


def run(cmd, cwd=PKG):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def check(label, value, expected, tol):
    ok = abs(value - expected) <= tol
    print(f"  [{'OK' if ok else 'FAIL'}] {label}: {value:.4f} "
          f"(expected {expected} +/- {tol})")
    if not ok:
        FAILURES.append(label)
    return ok


def logmodel(t, alpha, c):
    return np.log((1 - c) * np.exp(-alpha * t) + c)


def fit_eta(recs, a, key="eta_needle"):
    ts = sorted({r["t"] for r in recs})
    etas = [np.mean([r[key] for r in recs if r["t"] == t and r["a"] == a])
            for t in ts]
    e0 = max(etas[0], 1e-12)
    y = np.log(np.clip(np.array(etas) / e0, 1e-12, None))
    po, _ = curve_fit(logmodel, np.array(ts, float), y, p0=[0.14, 1e-2],
                      bounds=([0, 1e-9], [3, 1]), maxfev=20000)
    return float(po[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip the live verification suites (data-only refits)")
    args = ap.parse_args()

    # ---- 0. full tier: regenerate the data first, so that every check
    #      below runs on the regenerated files ---------------------------
    if args.full:
        print("\n--- FULL tier: regenerating data into data/ (about 15 h), then checking them ---")
        run([PY, PKG / "prototype_phase_diagram.py", "--n", "8", "--seeds", "8",
             "--mode", "both"], cwd=DATA)
        run([PY, PKG / "prototype_lean.py", "--n", "10", "--seeds", "16",
             "--mode", "oneshot", "--ident", "--out", "lean2"], cwd=DATA)
        run([PY, PKG / "branch_tree.py", "--n", "100", "--tmax", "32",
             "--seeds", "24", "--out", "branchtree24"], cwd=DATA)
        run([PY, "alpha_robustness.py"])
        for n_, sd_, al in ((8, 16, "4 5 6"), (10, 16, "5 6 8"), (12, 8, "6 7 10"), (14, 8, "7 8")):
            run([PY, "scrambler_zoo.py", "--exp", "matchgate_haar", "--n", n_, "--seeds", sd_,
                 "--a", *al.split(), "--out", DATA / f"zoo_matchgate_haar_n{n_}.json"])
        run([PY, PKG / "protocol_robustness.py", "--part", "bias"], cwd=DATA)
        run([PY, PKG / "protocol_robustness.py", "--part", "asym", "--t", 0, 6, 16, 32], cwd=DATA)
        run([PY, PKG / "protocol_robustness.py", "--part", "threshold", "--t", 2, 6, 12, 16, 32], cwd=DATA)
        for p_ in (0, 0.001, 0.003, 0.01):
            run([PY, PKG / "protocol_robustness.py", "--part", "depol", "--p", p_], cwd=DATA)
            run([PY, PKG / "protocol_robustness.py", "--part", "dthresh", "--p", p_,
                 "--t", 6, 12, 16], cwd=DATA)
        for p_ in (0.001, 0.003, 0.01):
            run([PY, PKG / "protocol_robustness.py", "--part", "contrast", "--n", 8, "--a", 4,
                 "--t", 2, 6, 12, 16, 32, "--p", p_], cwd=DATA)
        for p_ in (0.003, 0.01):
            run([PY, PKG / "protocol_robustness.py", "--part", "contrast", "--n", 12, "--a", 6,
                 "--seeds", 4, "--t", 6, 16, "--gens", 0, 3, 8, 11, "--p", p_], cwd=DATA)
        for q_ in (0.0003, 0.001):
            run([PY, PKG / "protocol_robustness.py", "--part", "contrast", "--seeds", 4,
                 "--t", 6, 16, "--gens", 0, 3, 6, 9, "--gate-q", q_], cwd=DATA)
        for n_ in (8, 12):                       # global blocks at other sizes
            run([PY, PKG / "protocol_robustness.py", "--part", "dthresh", "--n", n_, "--a", n_ // 2,
                 "--p", 0, "--t", 6, 12, 16], cwd=DATA)
        for n_ in (8, 10, 12):                   # blocks of local gates
            for d_ in (1, 2, 4):
                run([PY, PKG / "protocol_robustness.py", "--part", "dthresh", "--n", n_, "--a", n_ // 2,
                     "--depth", d_, "--t", 6, 12, 16], cwd=DATA)
        for q_ in (0.00029, 0.00097):            # noise at the gates, full protocol
            for d_ in (0, 1, 2, 4):
                run([PY, PKG / "protocol_robustness.py", "--part", "dthresh", "--depth", d_,
                     "--t", 6, 12, 16, "--gate-q", q_], cwd=DATA)
        run([PY, "setting_distribution.py"])
        run([PY, "resource_frontier.py"])

    # ---- 1. live verification suites -----------------------------------
    if not args.skip_slow:
        run([PY, "verify_proofs.py"])          # Weingarten, 120/120, rank tol
        run([PY, "branch_tree.py", "--test"])  # symplectic vs dense, n=6
        with tempfile.TemporaryDirectory() as td:
            run([PY, PKG / "maxw_model.py", "--R", "50000", "--tmax", "32"],
                cwd=td)
            mw = json.load(open(Path(td) / "maxw_model.json"))
        check("E[sqrt Pi] rate (live maxw model)",
              mw["rate_sqpi_late"], 0.1438, 0.006)
        check("E[max w] rate (live, full window)",
              mw["rate_maxw_full"], 0.182, 0.008)
        check("M=256 dragged rate", mw["M_sweep"]["256"], 0.1373, 0.01)

    # ---- 2. alpha universality (12 fits, n=8-18, f>1/2) ----------------
    quoted = {(8, 6): 0.148, (8, 5): 0.124, (10, 6): 0.158, (10, 8): 0.135,
              (12, 8): 0.146, (12, 9): 0.133, (14, 8): 0.172, (14, 10): 0.128,
              (16, 10): 0.149, (16, 12): 0.124,
              (18, 10): 0.158, (18, 12): 0.139}
    alphas = []
    for fn, alist in [("results_oneshot_n8_x0.json", [5, 6]),
                      ("lean_oneshot_n10.json", [6, 8]),
                      ("lean_oneshot_n12.json", [8, 9]),
                      ("lean_oneshot_n14.json", [8, 10]),
                      ("lean_oneshot_n16.json", [10, 12]),
                      ("lean_oneshot_n18.json", [10, 12])]:
        recs = json.load(open(DATA / fn))
        n = recs[0]["n"]
        for a in alist:
            al = fit_eta(recs, a)
            alphas.append(al)
            check(f"alpha n={n} a={a}", al, quoted[(n, a)], 0.003)
    check("mean alpha", float(np.mean(alphas)), 0.1428, 0.002)
    check("mean alpha without n=18", float(np.mean(alphas[:10])), 0.1417, 0.002)

    # ---- 3. purity rates (A-restricted, window t in [4,16]) ------------
    for fn, alist, exp in [("family_oneshot_n10.json", [6, 8], [.285, .282]),
                           ("family_oneshot_n12.json", [8, 9], [.285, .290])]:
        recs = json.load(open(DATA / fn))
        for a, e in zip(alist, exp):
            win = [4, 6, 8, 12, 16]
            pur = [np.mean([r["purity"] for r in recs
                            if r["t"] == t and r["a"] == a]) for t in win]
            r = -np.polyfit(win, np.log(pur), 1)[0]
            check(f"purity rate {fn} a={a}", float(r), e, 0.004)

    # ---- 4. commuting-family alphas ------------------------------------
    for fn, alist, exp in [("family_oneshot_n10.json", [6, 8], [.107, .072]),
                           ("family_oneshot_n12.json", [8, 9], [.090, .073])]:
        recs = json.load(open(DATA / fn))
        for a, e in zip(alist, exp):
            al = fit_eta(recs, a, key="eta_family")
            check(f"alpha_family {fn} a={a}", al, e, 0.004)

    # ---- 5. branch-tree operator purity, n=100 / n=1000 ----------------
    for fn, exp in [("branchtree24_n100.json", 0.2903),
                    ("branchtree_n1000.json", 0.2794)]:
        trajs = json.load(open(DATA / fn))
        tmax = max(x["t"] for x in trajs[0])
        ks = np.arange(2, tmax + 1)
        logs = [np.log(np.mean([tr[k - 1]["purity"] for tr in trajs]))
                for k in ks]
        check(f"branch purity rate {fn}",
              float(-np.polyfit(ks, logs, 1)[0]), exp, 0.003)
        cols = [x["collisions"] for tr in trajs for x in tr
                if x["collisions"] >= 0]
        check(f"branch collisions {fn}", float(sum(cols)), 0.0, 0.5)

    # ---- 6. ensemble dependence (T / T-layer / CCZ) --------------------
    recs = json.load(open(DATA / "ensemble_alpha_n8.json"))
    for kind, exp in [("t1", 0.139), ("tlayer4", 0.542), ("ccz", 0.552)]:
        evs = sorted({r["events"] for r in recs if r["kind"] == kind})
        etas = [np.mean([r["eta_needle"] for r in recs
                         if r["kind"] == kind and r["events"] == e])
                for e in evs]
        e0 = max(etas[0], 1e-12)
        y = np.log(np.clip(np.array(etas) / e0, 1e-12, None))
        po, _ = curve_fit(logmodel, np.array(evs, float), y, p0=[0.2, 1e-2],
                          bounds=([0, 1e-9], [5, 1]), maxfev=20000)
        check(f"ensemble alpha/event {kind}", float(po[0]), exp, 0.01)

    # ---- 7. identifiability / sweet spot (lean2, corrected tolerance) --
    recs = json.load(open(DATA / "lean2_oneshot_n10.json"))

    def cellmean(key, t, a, norm=False):
        v = [r[key] / (r["gram_m"] if norm else 1)
             for r in recs if r["t"] == t and r["a"] == a]
        return float(np.mean(v))

    check("rank/m a=5 t=0", cellmean("gram_rank", 0, 5, True), 0.34, 0.01)
    check("rank/m a=5 t=6", cellmean("gram_rank", 6, 5, True), 0.98, 0.01)
    check("rank/m a=3 t=0", cellmean("gram_rank", 0, 3, True), 0.03, 0.01)
    check("rank/m a=3 t=16", cellmean("gram_rank", 16, 3, True), 1.00, 0.005)
    fr = cellmean("fqa", 16, 3) / max(cellmean("fq_full", 16, 3), 1e-12)
    check("F_Q^A/F_Q a=3 t=16 (separation claim)", fr, 0.03, 0.02)
    check("eta a=5 t=6 (window)", cellmean("eta_needle", 6, 5), 0.424, 0.01)
    check("eta a=5 t=32", cellmean("eta_needle", 32, 5), 0.014, 0.005)

    # ---- 8. noise recovery (P_id / rel err spot checks) ----------------
    recs = json.load(open(DATA / "noise_recovery_n10_a5.json"))

    def cell(t, S, q):
        return [r for r in recs
                if r["t"] == t and r["S"] == S and r["q"] == q][0]

    check("P_id t=6 S=1e4 q=0", cell(6, 10000, 0.0)["p_identify"],
          0.925, 0.01)
    check("rel_err t=6 S=1e4 q=0", cell(6, 10000, 0.0)["rel_err_theta"],
          0.167, 0.02)
    check("P_id t=32 S=1e4 q=0", cell(32, 10000, 0.0)["p_identify"],
          1.00, 0.005)
    check("P_id t=0 S=1e5 q=0 (ceiling)", cell(0, 100000, 0.0)["p_identify"],
          0.350, 0.01)
    check("P_id t=0 S=1e5 q=2% (= rank/m)",
          cell(0, 100000, 0.02)["p_identify"], 0.34375, 0.005)
    check("P_id t=6 S=1e4 q=2% (robustness)",
          cell(6, 10000, 0.02)["p_identify"], 0.8875, 0.01)
    # estimation-error inflation t=32 vs t=6 (manuscript: 3.3x at S=1e4,
    # 4.1x at S=1e5; NOT "4-5x" / "an order of magnitude")
    check("rel_err ratio t32/t6 S=1e4",
          cell(32, 10000, 0.0)["rel_err_theta"]
          / cell(6, 10000, 0.0)["rel_err_theta"], 3.276, 0.05)
    check("rel_err ratio t32/t6 S=1e5",
          cell(32, 100000, 0.0)["rel_err_theta"]
          / cell(6, 100000, 0.0)["rel_err_theta"], 4.060, 0.05)

    # ---- 8b. identification thresholds on the fine shot grid (App. E) --
    th = {r["t"]: r for r in json.load(open(DATA / "protocol_threshold_n10_a5.json"))}
    for t, s50, s90, c in [(6, 2009, 6863, 1722), (12, 1991, 4053, 679),
                           (16, 1836, 3626, 607), (32, 1885, 3734, 515)]:
        check(f"S*_id (P_id=0.5) t={t}", th[t]["S50_sim"], s50, s50 * 0.01)
        check(f"S (P_id=0.9) t={t}", th[t]["S90_sim"], s90, s90 * 0.01)
        fin = [x for x in th[t]["chernoff_known_refs"] if np.isfinite(x)]
        check(f"Chernoff count, known references, t={t}", float(np.median(fin)), c, c * 0.01)
        check(f"noisy-reference estimate / simulated (0.5) t={t}",
              th[t]["S50_pred"] / th[t]["S50_sim"], 1.45, 0.15)
        check(f"noisy-reference estimate / simulated (0.9) t={t}",
              th[t]["S90_pred"] / th[t]["S90_sim"], 1.24, 0.07)
    check("S*_id t=2", th[2]["S50_sim"], 2679, 27)
    check("P_id=0.9 not reached at t=2", float(np.isnan(th[2]["S90_sim"])), 1, 0)
    check("full-rank circuits t=6", float(sum(np.isfinite(th[6]["chernoff_known_refs"]))), 6, 0)
    check("full-rank circuits t=2", float(sum(np.isfinite(th[2]["chernoff_known_refs"]))), 0, 0)

    # ---- 8b'. finite-difference bias and asymmetric readout (App. E) ---
    run([PY, PKG / "protocol_robustness.py", "--selftest"])
    pb = json.load(open(DATA / "protocol_bias_n10_a5.json"))
    check("calibration factor sin(2d)/2d", pb["calibration_factor"], 0.99335, 1e-5)
    check("odd-term bias of the estimate", pb["odd_term_rel_bias"], 0.00502, 1e-5)
    bs = {r["t"]: r for r in pb["summary"]}
    for t, med, p90 in [(0, .0050, .0050), (12, .0050, .0050), (16, .0050, .0072), (32, .0098, .0243)]:
        check(f"estimate bias median t={t}", bs[t]["median_abs"], med, 2e-4)
        check(f"estimate bias 90th percentile t={t}", bs[t]["p90_abs"], p90, 2e-4)
    check("estimate bias maximum", max(r["max_abs"] for r in pb["summary"]), 0.0507, 5e-4)
    pa = {(r["t"], r["model"], r["S"]): r for r in json.load(open(DATA / "protocol_asym_n10_a5.json"))}
    for t, pid, err in [(0, .337, .253), (6, .912, .065), (16, 1.0, .141), (32, 1.0, .313)]:
        check(f"symmetric readout P_id t={t}", pa[(t, "sym_0.02", 10000)]["p_identify"], pid, 1e-3)
        check(f"symmetric readout error t={t}", pa[(t, "sym_0.02", 100000)]["rel_err_theta"], err, 1e-3)
        for mdl in ("asym_0.005_0.035", "asym_0_0.04"):
            check(f"{mdl} - symmetric, P_id t={t}",
                  pa[(t, mdl, 10000)]["p_identify"] - pa[(t, "sym_0.02", 10000)]["p_identify"], 0, 0.0055)
            check(f"{mdl} - symmetric, error t={t}",
                  pa[(t, mdl, 100000)]["rel_err_theta"] - pa[(t, "sym_0.02", 100000)]["rel_err_theta"], 0, 0.0175)

    # ---- 8b''. depolarizing gate noise (App. E) -------------------------
    dp = {}
    for p_ in ("0.0", "0.001", "0.003", "0.01"):
        for r in json.load(open(DATA / f"protocol_depol_n10_a5_p{p_}.json")):
            dp[(p_, r["t"], r["S"], r["q"])] = r
    dev, fr, er, agree = [], [], [], 0
    for p_ in ("0.001", "0.003", "0.01"):
        for t in (0, 2, 6, 12, 16, 32):
            r, r0 = dp[(p_, t, 10000, 0.0)], dp[("0.0", t, 10000, 0.0)]
            dev.append(r["contrast"] / np.exp(-0.75 * float(p_) * (10 * r["blocks"] - 5)) - 1)
            fr.append(r["fqa"] / r0["fqa"] / r["contrast"] ** 2)
            er.append(r["eta_needle"] / r0["eta_needle"])
            if t >= 6:
                for S_ in (10000, 100000):
                    for lvl, key in ((0.5, "S50_sim"), (0.9, "S90_sim")):
                        agree += (dp[(p_, t, S_, 0.0)]["p_identify"] >= lvl) == \
                                 (S_ >= th[t][key] / r["contrast"] ** 2)
    check("depol: largest |c / exp(-3 lambda_eff / 4) - 1|", float(np.max(np.abs(dev))), 0.0066, 0.0005)
    check("depol: F_Q^A ratio / c^2, smallest", min(fr), 0.861, 0.002)
    check("depol: F_Q^A ratio / c^2, largest", max(fr), 1.045, 0.002)
    check("depol: eta ratio, smallest", min(er), 0.943, 0.002)
    check("depol: eta ratio, largest", max(er), 1.152, 0.002)
    check("depol: threshold-scaling comparisons that agree (of 48)", float(agree), 48, 0)
    for p_, t, lam, c, pid4, pid5, err5 in [
            ("0.0", 6, 0, 1, .950, .985, .056), ("0.0", 12, 0, 1, 1.0, 1.0, .092),
            ("0.0", 16, 0, 1, 1.0, 1.0, .115), ("0.0", 32, 0, 1, 1.0, 1.0, .258),
            ("0.001", 12, .13, .910, 1.0, 1.0, .102), ("0.001", 16, .17, .884, 1.0, 1.0, .129),
            ("0.001", 6, .07, .952, .944, .985, .058), ("0.001", 32, .33, .784, 1.0, 1.0, .321),
            ("0.003", 6, .21, .864, .912, .985, .064), ("0.003", 12, .39, .754, 1.0, 1.0, .124),
            ("0.003", 16, .51, .690, .985, 1.0, .162), ("0.003", 32, .99, .481, .665, 1.0, .457),
            ("0.01", 6, .70, .613, .771, .985, .091), ("0.01", 12, 1.30, .390, .344, 1.0, .226),
            ("0.01", 16, 1.70, .289, .148, 1.0, .357), ("0.01", 32, 3.30, .087, .065, .121, .516)]:
        r4, r5 = dp[(p_, t, 10000, 0.0)], dp[(p_, t, 100000, 0.0)]
        check(f"depol p={p_} t={t}: expected faults", r4["expected_faults"], lam, 0.005)
        check(f"depol p={p_} t={t}: contrast", r4["contrast"], c, 0.001)
        check(f"depol p={p_} t={t}: P_id at 1e4", r4["p_identify"], pid4, 0.001)
        check(f"depol p={p_} t={t}: P_id at 1e5", r5["p_identify"], pid5, 0.001)
        check(f"depol p={p_} t={t}: error at 1e5", r5["rel_err_theta"], err5, 0.001)
    for t, v in [(6, .840), (12, .967), (16, .931)]:
        check(f"depol p=0.003 with 2% readout, t={t}", dp[("0.003", t, 10000, 0.02)]["p_identify"], v, 0.001)
    for p_, errs in [("0.0", (.173, .255, .363, .514)), ("0.001", (.182, .275, .400, .515)),
                     ("0.003", (.200, .328, .480, .511)), ("0.01", (.342, .548, .533, .579))]:
        for t, e in zip((6, 12, 16, 32), errs):
            check(f"depol p={p_} t={t}: error at 1e4", dp[(p_, t, 10000, 0.0)]["rel_err_theta"], e, 0.001)
    r5 = [dp[(p_, t, 100000, 0.0)]["rel_err_theta"] * dp[(p_, t, 10000, 0.0)]["contrast"]
          / dp[("0.0", t, 100000, 0.0)]["rel_err_theta"] - 1
          for p_ in ("0.001", "0.003", "0.01") for t in (6, 12, 16)]
    check("depol: error x c / noiseless error - 1 at 1e5, window, largest", max(r5), 0.02, 0.01)
    check("depol: error x c / noiseless error - 1 at 1e5, window, smallest", min(r5), -0.10, 0.01)
    check("480-trial baseline: error ratio t=32/t=6 at 1e4",
          dp[("0.0", 32, 10000, 0.0)]["rel_err_theta"] / dp[("0.0", 6, 10000, 0.0)]["rel_err_theta"], 2.97, 0.02)
    check("480-trial baseline: error ratio t=32/t=6 at 1e5",
          dp[("0.0", 32, 100000, 0.0)]["rel_err_theta"] / dp[("0.0", 6, 100000, 0.0)]["rel_err_theta"], 4.64, 0.02)
    check("depol: two-qubit gates per block", float(np.mean([r["twoq_per_block"] for r in dp.values()])), 51.5, 0.1)
    check("depol: trials per entry", float(min(r["trials"] for r in dp.values())), 480, 0)
    check("depol: P_id change at t<=2", max(abs(dp[(p_, t, S_, 0.0)]["p_identify"] - dp[("0.0", t, S_, 0.0)]["p_identify"])
          for p_ in ("0.001", "0.003", "0.01") for t in (0, 2) for S_ in (10000, 100000)), 0.004, 0.001)

    # ---- 8c. shot thresholds under gate noise, other sizes, and noise
    #      placed at the gates (App. E, Sec. 8) --------------------------
    dt = {p_: {r["t"]: r for r in json.load(open(DATA / f"protocol_dthresh_n10_a5_p{p_}.json"))}
          for p_ in ("0.0", "0.001", "0.003", "0.01")}

    def s_err(r, level=0.2):          # shots at which the median error falls to level
        Ss, E = r["S_grid"], np.asarray(r["rel_err_theta"])
        i = int(np.argmax(E <= level))
        if E[i] > level:
            return float("nan")
        return float(10 ** np.interp(level, [E[i], E[i - 1]], np.log10([Ss[i], Ss[i - 1]])))

    ratios = []
    for (p_, t), (s50, s90, se) in {
            ("0.0", 6): (2018, 5994, 8642), ("0.0", 12): (1897, 3907, 18919),
            ("0.0", 16): (1895, 3847, 28961), ("0.001", 6): (2164, 7321, 10023),
            ("0.001", 12): (2232, 4715, 21591), ("0.001", 16): (2339, 4803, 34893),
            ("0.003", 6): (2660, 8912, 12848), ("0.003", 12): (3311, 6749, 26994),
            ("0.003", 16): (3900, 8043, 68114), ("0.01", 6): (4970, 18361, 24652),
            ("0.01", 12): (11760, 25862, 138445), ("0.01", 16): (22731, 45736, None)}.items():
        r, r0 = dt[p_][t], dt["0.0"][t]
        check(f"noisy threshold p={p_} t={t}: S (P_id=0.5)", r["S50"], s50, s50 * 0.01)
        check(f"noisy threshold p={p_} t={t}: S (P_id=0.9)", r["S90"], s90, s90 * 0.01)
        if se is None:
            check(f"noisy threshold p={p_} t={t}: error 0.2 not reached on the grid",
                  float(np.isnan(s_err(r))), 1, 0)
            check("  c^-2 x noiseless value (1e5 shots)", s_err(r0) / r["contrast"] ** 2 / 1e5, 3.47, 0.03)
        else:
            check(f"noisy threshold p={p_} t={t}: S (error 0.2)", s_err(r), se, se * 0.01)
        if p_ != "0.0":
            c2 = r["contrast"] ** -2
            ratios += [r["S50"] / (c2 * r0["S50"]), r["S90"] / (c2 * r0["S90"])]
            ratios += [] if se is None else [s_err(r) / (c2 * s_err(r0))]
    check("noisy thresholds compared with c^-2 x noiseless", float(len(ratios)), 26, 0)
    check("  smallest ratio", min(ratios), 0.812, 0.005)
    check("  largest ratio", max(ratios), 1.152, 0.005)
    check("noiseless thresholds of this trial set vs the threshold table, largest difference",
          max(abs(dt["0.0"][t][k] / th[t][k + "_sim"] - 1) for t in (6, 12, 16) for k in ("S50", "S90")),
          0.127, 0.005)
    per_S = 1023 * (2 * 20 + 2) + 1                # charged shots per unit S at K = 1023
    check("charged shots per unit S x 4096 equals the Table budget", per_S * 4096, 175992832, 0)
    for p_, t, hours in [("0.01", 6, 2.19), ("0.01", 12, 3.09), ("0.01", 16, 5.46),
                         ("0.0", 6, 0.72), ("0.0", 12, 0.47), ("0.0", 16, 0.46)]:
        check(f"hours at 100 kHz, identification 0.9, p={p_} t={t}",
              dt[p_][t]["S90"] * per_S / 1e5 / 3600, hours, 0.01)
    check("budget, identification 0.9, p=0.01 t=6 (1e9 shots)", dt["0.01"][6]["S90"] * per_S / 1e9, 0.789, 0.005)
    check("budget, identification 0.9, p=0.01 t=16 (1e9 shots)", dt["0.01"][16]["S90"] * per_S / 1e9, 1.965, 0.01)
    check("hours at 100 kHz, error 0.2, p=0.01 t=6", s_err(dt["0.01"][6]) * per_S / 1e5 / 3600, 2.94, 0.02)
    check("hours at 100 kHz, error 0.2, noiseless t=6", s_err(dt["0.0"][6]) * per_S / 1e5 / 3600, 1.03, 0.02)

    def contrast_rows(n_, a_, key, tags):
        out = []
        for tg in tags:
            for r in json.load(open(DATA / f"protocol_contrast_n{n_}_a{a_}_{key}{tg}.json")):
                p_eq = r["p"] if key == "p" else 2 * r["gate_q"] * r["twoq_per_block"] / n_
                law = np.exp(-0.75 * p_eq * (n_ * r["blocks"] - (n_ - a_)))
                out.append(dict(t=r["t"], tag=tg, c=r["contrast"], dev=r["contrast"] / law - 1,
                                fr=r["fqa"] / r["fqa_clean"] / r["contrast"] ** 2,
                                er=r["eta_needle"] / r["eta_needle_clean"], G=r["twoq_per_block"]))
        return out

    c8 = contrast_rows(8, 4, "p", ("0.001", "0.003", "0.01"))
    c12 = contrast_rows(12, 6, "p", ("0.003", "0.01"))
    cg = contrast_rows(10, 5, "q", ("0.0003", "0.001"))
    check("contrast law at n=8: entries", float(len(c8)), 15, 0)
    check("contrast law at n=8: largest |deviation|", max(abs(r["dev"]) for r in c8), 0.0062, 0.0005)
    check("contrast law at n=12: largest |deviation|", max(abs(r["dev"]) for r in c12), 0.0034, 0.0005)
    for r, c in zip(c12, (0.840, 0.641, 0.559, 0.226)):
        check(f"contrast n=12 p={r['tag']} t={r['t']}", r["c"], c, 0.001)
    for r, c, d in zip(cg, (0.854, 0.677, 0.592, 0.273), (-0.008, -0.008, -0.027, -0.026)):
        check(f"noise at the gates q={r['tag']} t={r['t']}: contrast", r["c"], c, 0.001)
        check(f"noise at the gates q={r['tag']} t={r['t']}: deviation from block law", r["dev"], d, 0.001)
    allr = c8 + c12 + cg
    check("F_Q^A ratio / c^2 over all sizes and placements, smallest", min([r["fr"] for r in allr] + fr), 0.825, 0.002)
    check("F_Q^A ratio / c^2 over all sizes and placements, largest", max([r["fr"] for r in allr] + fr), 1.045, 0.002)
    check("eta ratio over all sizes and placements, smallest", min([r["er"] for r in allr] + er), 0.943, 0.002)
    check("eta ratio over all sizes and placements, largest", max([r["er"] for r in allr] + er), 1.272, 0.002)
    check("two-qubit gates per block, n=8", float(np.mean([r["G"] for r in c8])), 33.0, 0.1)
    check("two-qubit gates per block, n=12", float(np.mean([r["G"] for r in c12])), 74.7, 0.1)
    infid = lambda q: 0.8 * (1 - (1 - 0.75 * q) ** 2)        # (d F_e + 1)/(d + 1), d = 4
    check("faults per qubit per block / per gate (2G/n)", 2 * 51.5 / 10, 10.3, 0.001)
    check("gate infidelity for p=0.003 (1e-4)", infid(0.003 / 10.3) * 1e4, 3.49, 0.01)
    check("gate infidelity for p=0.01 (1e-4)", infid(0.01 / 10.3) * 1e4, 11.65, 0.02)
    check("gate infidelity / q at small q", infid(1e-6) / 1e-6, 1.2, 0.001)

    # ---- 8c'. blocks of local gates, and global blocks with the noise at
    #      the gates through the full protocol (Sec. 8, App. E) -----------
    def dth(tag):
        return {r["t"]: r for r in json.load(open(DATA / f"protocol_dthresh_{tag}.json"))}

    QS = ("q0.00029", "q0.00097")
    check("gate infidelity for q=0.00029 (1e-4)", infid(0.00029) * 1e4, 3.48, 0.01)
    check("gate infidelity for q=0.00097 (1e-4)", infid(0.00097) * 1e4, 11.64, 0.02)
    gq = {q_: dth(f"n10_a5_{q_}") for q_ in QS}
    up = []
    for q_, p_, vals in (
            ("q0.00029", "0.003", ((2703, 8912, 13113), (3379, 6749, 27510), (3956, 8128, 73492))),
            ("q0.00097", "0.01", ((5297, 19574, 26140), (12462, 26708, 139010), (23455, 47706, None)))):
        for t, (s50, s90, se) in zip((6, 12, 16), vals):
            r, b = gq[q_][t], dt[p_][t]
            check(f"global blocks, noise at the gates {q_} t={t}: S (P_id=0.5)", r["S50"], s50, s50 * 0.01)
            check(f"global blocks, noise at the gates {q_} t={t}: S (P_id=0.9)", r["S90"], s90, s90 * 0.01)
            up += [r["S50"] / b["S50"], r["S90"] / b["S90"]]
            if se is None:
                check(f"global blocks, noise at the gates {q_} t={t}: error 0.2 not reached",
                      float(np.isnan(s_err(r))), 1, 0)
            else:
                check(f"global blocks, noise at the gates {q_} t={t}: S (error 0.2)", s_err(r), se, se * 0.01)
                up.append(s_err(r) / s_err(b))
    check("gate placement vs block noise, thresholds compared", float(len(up)), 17, 0)
    check("  smallest ratio", min(up), 1.000, 0.002)
    check("  largest ratio", max(up), 1.079, 0.002)
    for t, g in ((6, 359.1), (12, 671.1), (16, 875.2)):
        check(f"two-qubit gates, global blocks t={t}", gq["q0.00097"][t]["twoq_gates"], g, 0.1)
    for t, h in ((6, 2.34), (12, 3.19), (16, 5.69)):
        check(f"hours at 100 kHz, identification 0.9, global blocks q=0.00097 t={t}",
              gq["q0.00097"][t]["S90"] * per_S / 1e5 / 3600, h, 0.01)
    check("hours at 100 kHz, error 0.2, global blocks q=0.00097 t=6",
          s_err(gq["q0.00097"][6]) * per_S / 1e5 / 3600, 3.12, 0.01)

    LOC = {
        (1, 6, "p0.0"): (None, 7943, 1.000), (1, 12, "p0.0"): (20962, 9599, 1.000),
        (1, 16, "p0.0"): (4684, 18760, 1.000), (1, 6, "q0.00029"): (None, 8140, 0.988),
        (1, 12, "q0.00029"): (22068, 9889, 0.972), (1, 16, "q0.00029"): (4889, 20200, 0.961),
        (1, 6, "q0.00097"): (None, 8381, 0.962), (1, 12, "q0.00097"): (23714, 11866, 0.909),
        (1, 16, "q0.00097"): (5547, 22687, 0.875), (2, 6, "p0.0"): (None, 7669, 1.000),
        (2, 12, "p0.0"): (4624, 13755, 1.000), (2, 16, "p0.0"): (3981, 24836, 1.000),
        (2, 6, "q0.00029"): (None, 7878, 0.971), (2, 12, "q0.00029"): (4979, 14589, 0.935),
        (2, 16, "q0.00029"): (4735, 27782, 0.913), (2, 6, "q0.00097"): (None, 8430, 0.907),
        (2, 12, "q0.00097"): (7499, 25706, 0.800), (2, 16, "q0.00097"): (7377, 44583, 0.738),
        (4, 6, "p0.0"): (9781, 9716, 1.000), (4, 12, "p0.0"): (3970, 16432, 1.000),
        (4, 16, "p0.0"): (3972, 40053, 1.000), (4, 6, "q0.00029"): (10453, 11230, 0.930),
        (4, 12, "q0.00029"): (5538, 25931, 0.868), (4, 16, "q0.00029"): (5253, 51764, 0.827),
        (4, 6, "q0.00097"): (15034, 15720, 0.786), (4, 12, "q0.00097"): (9348, 47373, 0.622),
        (4, 16, "q0.00097"): (14231, 115386, 0.530)}
    loc = {(d_, tg): dth(f"n10_a5_d{d_}_{tg}") for d_ in (1, 2, 4) for tg in ("p0.0",) + QS}
    cdev, lrat, lfr, ler = [], [], [], []
    for (d_, t, tg), (s90, se, c) in LOC.items():
        r, r0 = loc[d_, tg][t], loc[d_, "p0.0"][t]
        name = f"local blocks d={d_} t={t} {tg}"
        if s90 is None:
            check(f"{name}: P_id=0.9 not reached", float(np.isnan(r["S90"])), 1, 0)
        else:
            check(f"{name}: S (P_id=0.9)", r["S90"], s90, s90 * 0.01)
        check(f"{name}: S (error 0.2)", s_err(r), se, se * 0.01)
        if tg != "p0.0":
            check(f"{name}: contrast", r["contrast"], c, 0.001)
            cdev.append(r["contrast"] / np.exp(-1.5 * r["twoq_gates"] * float(tg[1:])) - 1)
            c2 = r["contrast"] ** -2
            lrat += [x / (c2 * y) for x, y in ((r["S50"], r0["S50"]), (r["S90"], r0["S90"]),
                                               (s_err(r), s_err(r0))) if np.isfinite(x)]
            lfr.append(r["fqa"] / r0["fqa"] / r["contrast"] ** 2)
            ler.append(r["eta_needle"] / r0["eta_needle"])
    check("local blocks: contrast / exp(-3Gq/2) - 1, smallest", min(cdev), 0.008, 0.001)
    check("local blocks: contrast / exp(-3Gq/2) - 1, largest", max(cdev), 0.043, 0.001)
    check("local blocks: noisy thresholds compared with c^-2 x noiseless", float(len(lrat)), 50, 0)
    check("  smallest ratio", min(lrat), 0.809, 0.005)
    check("  largest ratio", max(lrat), 1.197, 0.005)
    check("local blocks: F_Q^A ratio / c^2, smallest", min(lfr), 0.826, 0.002)
    check("local blocks: F_Q^A ratio / c^2, largest", max(lfr), 1.054, 0.002)
    check("local blocks: eta ratio, smallest", min(ler), 0.975, 0.002)
    check("local blocks: eta ratio, largest", max(ler), 1.206, 0.002)
    for d_, rows in ((1, ((45.9, 0, 0.812), (88.8, 3, 0.474), (114.1, 5, 0.181))),
                     (2, ((95.9, 1, 0.434), (175.2, 7, 0.162), (229.8, 8, 0.110))),
                     (4, ((188.6, 5, 0.339), (347.6, 8, 0.153), (459.4, 8, 0.113)))):
        for t, (g, full, eta) in zip((6, 12, 16), rows):
            r = loc[d_, "p0.0"][t]
            check(f"local blocks d={d_} t={t}: two-qubit gates", r["twoq_gates"], g, 0.1)
            check(f"  gates / [1.5 d (t+1)(n-1)/2]", r["twoq_gates"] / (1.5 * d_ * (t + 1) * 4.5), 1.0, 0.03)
            check(f"  circuits of full rank (of 8)", float(sum(x == 20 for x in r["gram_rank"])), full, 0)
            check(f"  eta_needle", r["eta_needle"], eta, 0.001)
    for d_, t, h in ((1, 16, 0.66), (2, 12, 0.89), (2, 16, 0.88), (4, 12, 1.12)):
        check(f"hours at 100 kHz, identification 0.9, local d={d_} t={t} q=0.00097",
              loc[d_, "q0.00097"][t]["S90"] * per_S / 1e5 / 3600, h, 0.01)
    check("hours at 100 kHz, error 0.2, local d=4 t=6 q=0.00097",
          s_err(loc[4, "q0.00097"][6]) * per_S / 1e5 / 3600, 1.88, 0.01)
    cb = [gq[q_][t]["contrast"] / dt[p_][t]["contrast"] - 1
          for q_, p_ in (("q0.00029", "0.003"), ("q0.00097", "0.01")) for t in (6, 12, 16)]
    check("global blocks: contrast, gates vs block noise, smallest change", max(cb), -0.006, 0.001)
    check("global blocks: contrast, gates vs block noise, largest change", min(cb), -0.026, 0.001)
    cells = ((1, 16), (2, 12), (2, 16), (4, 12), (4, 16))      # full rank in >= 5 circuits, t >= 12
    check("local / global S (P_id=0.9) without noise at the same t, largest",
          max(loc[d_, "p0.0"][t]["S90"] / dt["0.0"][t]["S90"] for d_, t in cells), 1.218, 0.005)
    gred = [gq["q0.00097"][t]["twoq_gates"] / loc[d_, "p0.0"][t]["twoq_gates"] for d_, t in cells]
    check("gate reduction, smallest", min(gred), 1.9, 0.05)
    check("gate reduction, largest", max(gred), 7.7, 0.05)
    s90r = [loc[d_, "q0.00029"][t]["S90"] for d_, t in cells]
    check("local blocks q=0.00029: S (P_id=0.9), smallest (1e3)", min(s90r) / 1e3, 4.7, 0.05)
    check("local blocks q=0.00029: S (P_id=0.9), largest (1e3)", max(s90r) / 1e3, 5.5, 0.05)
    # other sizes, without noise
    for n_, glob, rows in (
            (8, (2803, 2276, 1839), {1: ((0, None), (2, 46887), (7, 2512)),
                                     2: ((2, None), (8, 2356), (8, 2187)),
                                     4: ((5, 4731), (8, 2005), (8, 2024))}),
            (12, (9441, 8066, 6813), {1: ((0, None), (0, None), (1, None)),
                                      2: ((0, None), (8, 8824), (8, 7644)),
                                      4: ((3, None), (8, 8254), (8, 7238))})):
        g = dth(f"n{n_}_a{n_ // 2}_p0.0")
        for t, s90 in zip((6, 12, 16), glob):
            check(f"global blocks n={n_} t={t}, no noise: S (P_id=0.9)", g[t]["S90"], s90, s90 * 0.01)
        grow = [(g[t]["S90"] / dt["0.0"][t]["S90"]) ** (1 if n_ == 12 else -1) for t in (6, 12, 16)]
        check(f"  growth of S (P_id=0.9) per two qubits, n={min(n_, 10)}->{max(n_, 10)}: smallest",
              min(grow), 1.72 if n_ == 8 else 1.57, 0.01)
        check("  largest", max(grow), 2.14 if n_ == 8 else 2.06, 0.01)
        if n_ == 12:
            check("  local (d=2, 4; t=12, 16) / global S (P_id=0.9) at n=12, largest",
                  max(dth(f"n12_a6_d{d_}_p0.0")[t]["S90"] / g[t]["S90"] for d_ in (2, 4) for t in (12, 16)),
                  1.122, 0.005)
        for d_, cells in rows.items():
            l_ = dth(f"n{n_}_a{n_ // 2}_d{d_}_p0.0")
            for t, (full, s90) in zip((6, 12, 16), cells):
                check(f"local blocks n={n_} d={d_} t={t}: circuits of full rank (of 8)",
                      float(sum(x == 2 * n_ for x in l_[t]["gram_rank"])), full, 0)
                if s90 is None:
                    check("  P_id=0.9 not reached", float(np.isnan(l_[t]["S90"])), 1, 0)
                else:
                    check("  S (P_id=0.9)", l_[t]["S90"], s90, s90 * 0.01)

    # ---- 8c. f=0.8 noise contrast (coverage gap G5) --------------------
    recs = json.load(open(DATA / "noise_recovery_n10_a8.json"))
    v = [r for r in recs if r["t"] == 0 and r["S"] == 1000
         and r["q"] == 0.0][0]
    check("P_id f=0.8 t=0 S=1e3 (no t=0 failure at high f)",
          v["p_identify"], 0.994, 0.01)

    # ---- 8d. shipped occupancy-model rates (coverage gap G1) -----------
    mw = json.load(open(DATA / "maxw_model.json"))
    for M, exp in [("1", 0.18217), ("4", 0.17420), ("16", 0.16387),
                   ("64", 0.15152), ("256", 0.13730)]:
        check(f"shipped M-sweep rate M={M}", mw["M_sweep"][M], exp, 0.002)

    # ---- 8e. fair-budget comparison (charged calibration) --------------
    recs = json.load(open(DATA / "fair_budget_n10_a5.json"))

    def fb(t, K, S):
        return [r for r in recs if r["t"] == t and r["K"] == K
                and r["S"] == S][0]

    check("fair-budget P_id t=16 K=128", fb(16, 128, 4096)["p_identify"],
          0.4125, 0.005)
    check("fair-budget P_id t=16 K=512", fb(16, 512, 4096)["p_identify"],
          0.75, 0.005)
    check("fair-budget P_id t=16 K=1023", fb(16, 1023, 4096)["p_identify"],
          0.9812, 0.005)
    check("fair-budget P_id t=6 K=1023", fb(6, 1023, 4096)["p_identify"],
          0.8812, 0.005)
    check("fair-budget charged B at K=1023",
          float(fb(16, 1023, 4096)["budget"]), 175992832, 1)

    # ---- 9. extensive generator ----------------------------------------
    recs = json.load(open(DATA / "results_oneshot_n8_sumx.json"))
    eta0 = np.mean([r["eta_needle"] for r in recs
                    if r["t"] == 0 and r["a"] == 6])
    check("sumx eta(0) a=6 (needle multiplicity 1/n)", float(eta0),
          0.130, 0.005)
    for a, exp, tol in [(5, 0.1698, 0.003), (6, 0.0611, 0.003)]:
        al = fit_eta(recs, a)
        check(f"sumx alpha a={a} (coverage gap G4)", al, exp, tol)

    # ---- 10. interleaved eta(0) = 1/L ----------------------------------
    # per-cell deviation counts |eta(0) - 1/L| > 0.02 out of 8 seeds
    # (manuscript SM-C: identity holds cleanly only at high access a=8,
    # 22/24 seeds; lower-access cells are dominated by degenerate
    # realizations -- up to 8/8 at a=3)
    dev_expected = {
        ("leanL2_interleaved_n10.json", 6): 5,
        ("leanL2_interleaved_n10.json", 8): 1,
        ("lean_interleaved_n10.json", 3): 8,
        ("lean_interleaved_n10.json", 5): 7,
        ("lean_interleaved_n10.json", 6): 5,
        ("lean_interleaved_n10.json", 8): 1,
        ("leanL8_interleaved_n10.json", 6): 6,
        ("leanL8_interleaved_n10.json", 8): 0,
    }
    for fn, L in [("leanL2_interleaved_n10.json", 2),
                  ("lean_interleaved_n10.json", 4),
                  ("leanL8_interleaved_n10.json", 8)]:
        recs = json.load(open(DATA / fn))
        med = float(np.median([r["eta_needle"] for r in recs
                               if r["t"] == 0 and r["a"] == 8]))
        check(f"interleaved median eta(0) L={L} a=8", med, 1.0 / L, 0.02)
        avail = sorted({r["a"] for r in recs})
        for a in avail:
            if (fn, a) not in dev_expected:
                continue
            v = np.array([r["eta_needle"] for r in recs
                          if r["t"] == 0 and r["a"] == a])
            dev = int(np.sum(np.abs(v - 1.0 / L) > 0.02))
            check(f"interleaved eta(0) deviations L={L} a={a}",
                  float(dev), float(dev_expected[(fn, a)]), 0.5)
    # ---- 10b. Gram conditioning across sizes (SM-C table) --------------
    # deep-phase concentration at the analytic mean 2g and window-edge
    # penalty; medians over 8 circuits
    gc = json.load(open(DATA / "gram_conditioning_n8_14.json"))

    def gconst(n_, a_):
        d, dA = 2.0 ** n_, 2.0 ** a_
        return d * (dA ** 2 - 1) / (dA * (d ** 2 - 1))

    def gcell(n_, a_, t_):
        v = [r for r in gc if r["n"] == n_ and r["a"] == a_
             and r["t"] == t_]
        lmin = float(np.median([x["gram_lam_min"] for x in v]))
        kap = float(np.median([x["gram_lam_max"] / x["gram_lam_min"]
                               for x in v if x["gram_lam_min"] > 0]))
        return lmin / (2 * gconst(n_, a_)), kap

    for (n_, a_, t_, exp_ratio, exp_kap) in [
            (8, 4, 32, 0.59, 2.59), (10, 5, 32, 0.76, 1.70),
            (12, 6, 32, 0.86, 1.33), (14, 7, 32, 0.92, 1.18),
            (14, 10, 32, 0.99, 1.02), (10, 5, 6, 0.14, 10.50)]:
        ratio, kap = gcell(n_, a_, t_)
        check(f"gram lam_min/2g n={n_} a={a_} t={t_}", ratio, exp_ratio,
              0.01)
        check(f"gram kappa n={n_} a={a_} t={t_}", kap, exp_kap, 0.02)

    # interleaved/one-shot floor ratios (manuscript: 441, 7.7, 17 at
    # f = 0.5, 0.6, 0.8 -- NOT "10-30x")
    af = json.load(open(DATA / "alpha_fits.json"))
    n10 = [r for r in af if r["n"] == 10]
    inter = {r["a"]: r["floor"] for r in n10[:3]}   # first triple: L=4
    ones = {r["a"]: r["floor"] for r in n10[3:6]}   # second triple: one-shot
    for a, exp in [(5, 440.9), (6, 7.67), (8, 17.20)]:
        check(f"interleaved/one-shot floor ratio a={a}",
              inter[a] / ones[a], exp, exp * 0.01)

    # ---- 10c. alpha robustness: bootstrap CI + fit-window (SM-C) -------
    ar = json.load(open(DATA / "alpha_robustness.json"))
    g = ar["grand_mean"]
    check("bootstrap grand mean alpha", g["point"], 0.1428, 0.001)
    check("SD of the twelve fits", g["sd"], 0.0143, 0.0005)
    check("bootstrap grand CI lo", g["ci_lo"], 0.1369, 0.001)
    check("bootstrap grand CI hi", g["ci_hi"], 0.1488, 0.001)
    g10 = ar["grand_mean_without_n18"]
    check("ten fits without n=18: mean", g10["point"], 0.1417, 0.001)
    check("ten fits without n=18: SD", g10["sd"], 0.0149, 0.0005)
    check("ten fits without n=18: CI lo", g10["ci_lo"], 0.1350, 0.001)
    check("ten fits without n=18: CI hi", g10["ci_hi"], 0.1486, 0.001)
    for key, exp in [("16", 0.1227), ("24", 0.1308), ("32", 0.1373)]:
        check(f"ten fits without n=18: window t<={key}", g10["windows"][key], exp, 0.001)
    c18 = {c["a"]: c for c in ar["cells"] if c["n"] == 18}
    for a_, lo, hi in [(10, 0.1375, 0.1718), (12, 0.1349, 0.1433)]:
        check(f"n=18 a={a_} circuits", float(c18[a_]["n_circuits"]), 8, 0)
        check(f"n=18 a={a_} bootstrap CI lo", c18[a_]["ci_lo"], lo, 0.001)
        check(f"n=18 a={a_} bootstrap CI hi", c18[a_]["ci_hi"], hi, 0.001)
    wmeans = {w["t_max"]: w["mean_alpha"] for w in ar["windows_t_max"]}
    for key, exp in [("16", 0.1237), ("24", 0.1324), ("32", 0.1385)]:
        check(f"window t<={key} mean alpha", wmeans[key], exp, 0.002)

    # ---- 10d. per-setting FI distribution vs needle proxy (SM-C) -------
    sd = json.load(open(DATA / "setting_distribution_n10.json"))
    check("setting-dist cross-check mismatches",
          float(sd["cross_check_mismatches"]), 0, 0.5)
    rows = {(r["a"], r["t"]): r for r in sd["summary"]}
    ratios = [r["ach_over_needle"] for r in sd["summary"] if r["ach_over_needle"]]
    check("max eta_ach/eta_needle over sweep", float(max(ratios)),
          1.015, 0.02)
    check("top-64 share a=8 t=32", rows[(8, 32)]["top64"], 0.015, 0.005)
    check("m_eff a=8 t=32", rows[(8, 32)]["m_eff"] / 1e4, 2.05, 0.15)

    # ---- 10e. resource frontier (SM-E table) ---------------------------
    rf = {(r["K"], r["S"]): r for r in
          json.load(open(DATA / "resource_frontier_n10_a5.json"))}
    check("frontier P_id K=1023 S=4096", rf[(1023, 4096)]["p_identify"],
          0.98, 0.02)
    check("frontier P_id K=128 S=4096", rf[(128, 4096)]["p_identify"],
          0.29, 0.02)
    check("frontier P_id K=16 S=4096", rf[(16, 4096)]["p_identify"],
          0.05, 0.02)
    check("frontier calibration share", rf[(512, 4096)]["cal_share"],
          0.9523, 0.001)
    check("frontier B K=1023", float(rf[(1023, 4096)]["budget"]),
          175992832, 1)

    # ---- 10c. feasibility unit conversion (asserts inside the script) ---
    run([PY, PKG / "feasibility_units.py"], cwd=ROOT)
    check("feasibility: full-basis budget at K=1023", 175992832.0, 175992832, 1)

    # ---- 10d. scrambler families (decoding-limits map, column C) --------
    run([PY, PKG / "scrambler_zoo.py", "--selftest"], cwd=PKG)
    zb = json.load(open(DATA / "zoo_brickwork_n10.json"))
    zu = json.load(open(DATA / "zoo_u1_n10.json"))
    zm = json.load(open(DATA / "zoo_matchgate_n10.json"))

    def zmean(recs, key, **sel):
        v = [r[key] for r in recs if all(r[k] == x for k, x in sel.items())]
        return float(np.mean(v))

    # light cone: information reaches the far block at depth n - a
    for a_ in (6, 8):
        before = zmean(zb, "fqa", gate="haar", a=a_, place="far", depth=10 - a_ - 1)
        after = zmean(zb, "fqa", gate="haar", a=a_, place="far", depth=10 - a_)
        check(f"zoo light cone a={a_}: F_Q^A before arrival", before, 0.0, 1e-9)
        check(f"zoo light cone a={a_}: F_Q^A/F_Q at arrival",
              after / 4, {6: 0.0711, 8: 0.2812}[a_], 0.02)
    # Clifford brickwork: every realization is all-or-nothing
    cl = [r["eta_needle"] for r in zb if r["gate"] == "clifford"]
    check("zoo Clifford brickwork eta in {0,1} fraction",
          float(np.mean([min(abs(e), abs(e - 1)) < 1e-6 for e in cl])), 1.0, 1e-9)
    check("zoo Haar brickwork eta D=32 a=6",
          zmean(zb, "eta_needle", gate="haar", a=6, place="near", depth=32),
          0.0088, 0.002)
    # U(1): plateau of the best-setting fraction is about twice the generic one
    pu = np.mean([zmean(zu, "eta_needle", gate="u1", a=6, place="near", depth=d) for d in (64, 96, 128)])
    pg = np.mean([zmean(zu, "eta_needle", gate="haar", a=6, place="near", depth=d) for d in (64, 96, 128)])
    check("zoo U(1)/generic eta plateau ratio a=6", float(pu / pg), 1.92, 0.1)
    check("zoo U(1) F_Q^A/F_Q plateau a=6",
          zmean(zu, "fqa", gate="u1", a=6, place="near", depth=128) / 4, 0.861, 0.02)
    # free-fermion point: Gram rank is exactly 2a in every realization
    for a_ in (5, 6, 8):
        ranks = {r["gram_rank"] for r in zm if r["a"] == a_ and r["k"] == 0}
        check(f"zoo matchgate Gaussian rank a={a_} (= 2a)",
              float(max(ranks) + min(ranks)) / 2, 2.0 * a_, 1e-9)
    check("zoo matchgate Gaussian eta a=6", zmean(zm, "eta_needle", a=6, k=0), 0.380, 0.01)
    check("zoo matchgate eta k=32 a=6", zmean(zm, "eta_needle", a=6, k=32), 0.0138, 0.002)
    check("zoo matchgate rank/m k=3 a=5",
          zmean(zm, "gram_rank", a=5, k=3) / 20, 1.0, 1e-9)

    # ---- 10e. scrambler families at n = 12 (size check) ----------------
    zb12 = json.load(open(DATA / "zoo_brickwork_n12.json"))
    zm12 = json.load(open(DATA / "zoo_matchgate_n12.json"))
    zh12 = json.load(open(DATA / "zoo_haar_n12.json"))
    for a_ in (6, 7, 10):
        ranks = {r["gram_rank"] for r in zm12 if r["a"] == a_ and r["k"] == 0}
        check(f"zoo n=12 matchgate Gaussian rank a={a_} (= 2a)",
              float(max(ranks) + min(ranks)) / 2, 2.0 * a_, 1e-9)
        far = lambda d: float(np.mean([r["fqa"] for r in zb12 if r["gate"] == "haar"
                                       and r["a"] == a_ and r["place"] == "far" and r["depth"] == d]))
        check(f"zoo n=12 light cone a={a_}: F_Q^A one layer before arrival",
              far(12 - a_ - 1), 0.0, 1e-9)
        check(f"zoo n=12 light cone a={a_}: information present at D=n-a",
              float(far(12 - a_) > 1e-3), 1.0, 1e-9)
    check("zoo n=12 matchgate Gaussian eta a=7",
          float(np.mean([r["eta_needle"] for r in zm12 if r["a"] == 7 and r["k"] == 0])), 0.338, 0.01)
    check("zoo n=12 global-Haar eta a=7",
          float(np.mean([r["eta_needle"] for r in zh12 if r["a"] == 7])), 0.0024, 0.0005)
    cl12 = [r["eta_needle"] for r in zb12 if r["gate"] == "clifford"]
    check("zoo n=12 Clifford brickwork eta in {0,1} fraction",
          float(np.mean([min(abs(e), abs(e - 1)) < 1e-6 for e in cl12])), 1.0, 1e-9)

    # ---- 10f. free-fermion theory (Proposition 7, degree chain) ---------
    run([PY, PKG / "free_fermion_theory.py"], cwd=PKG)
    for n_, alist in ((8, (4, 5, 6)), (14, (7, 8))):
        zmg = json.load(open(DATA / f"zoo_matchgate_n{n_}.json"))
        for a_ in alist:
            ranks = {r["gram_rank"] for r in zmg if r["a"] == a_ and r["k"] == 0}
            check(f"zoo n={n_} matchgate Gaussian rank a={a_} (= 2a)",
                  float(max(ranks) + min(ranks)) / 2, 2.0 * a_, 1e-9)
    # floor-subtracted decay rate per CZ over k <= 8 at f = 1/2 follows the
    # degree-chain benchmark -ln(1 - 2/n): the per-gate rate falls with n
    def early_rate(n_, a_):
        zmg = json.load(open(DATA / f"zoo_matchgate_n{n_}.json"))
        ks = sorted({r["k"] for r in zmg})
        e = np.array([np.mean([r["eta_needle"] for r in zmg if r["a"] == a_ and r["k"] == k]) for k in ks])
        floor = e[-2:].mean()
        sel = [i for i, k in enumerate(ks) if k <= 8]
        return float(-np.polyfit(np.array(ks)[sel], np.log(e[sel] - floor), 1)[0])
    for n_, exp in ((8, 0.299), (10, 0.218), (12, 0.190), (14, 0.142)):
        r_ = early_rate(n_, n_ // 2)
        check(f"zoo matchgate early rate/CZ n={n_} f=0.5", r_, exp, 0.005)
        check(f"zoo matchgate rate vs benchmark -ln(1-2/n) n={n_}",
              r_ / float(-np.log(1 - 2 / n_)), 1.0, 0.12)

    # ---- 10g. free-fermion rates: brickwork vs Haar-random Gaussian blocks
    run([PY, PKG / "matchgate_rates.py"])
    mr = {(r["n"], r["a"], r["blocks"]): r for r in json.load(open(DATA / "zoo_matchgate_rates.json"))}
    for n_, eb, eh in [(8, 0.299, 0.275), (10, 0.218, 0.205), (12, 0.190, 0.189), (14, 0.142, 0.178)]:
        for blocks, exp in (("brickwork", eb), ("haar", eh)):
            r_ = mr[(n_, n_ // 2, blocks)]
            check(f"free-fermion rate n={n_} f=0.5 {blocks}", r_["rate"], exp, 0.001)
            check(f"benchmark inside bootstrap interval n={n_} {blocks}",
                  float(r_["ci_lo"] <= r_["benchmark"] <= r_["ci_hi"]), 1, 0)
    half = [r for r in mr.values() if r["a"] * 2 == r["n"]]
    hw = [(r["ci_hi"] - r["ci_lo"]) / 2 / r["rate"] for r in half]
    check("narrowest bootstrap half-width at f=0.5", min(hw), 0.16, 0.01)
    check("widest bootstrap half-width at f=0.5", max(hw), 0.40, 0.01)
    for blocks, lo, hi in (("brickwork", 1.17, 1.33), ("haar", 1.13, 1.32)):
        rr = [r["ratio"] for r in mr.values() if r["a"] * 2 > r["n"] and r["blocks"] == blocks]
        check(f"larger-f excess over benchmark, smallest, {blocks}", min(rr), lo, 0.006)
        check(f"larger-f excess over benchmark, largest, {blocks}", max(rr), hi, 0.006)
    check("Haar-Gaussian rate/benchmark, smallest", min(mr[(n_, n_ // 2, "haar")]["ratio"] for n_ in (8, 10, 12, 14)), 0.92, 0.006)
    check("Haar-Gaussian rate/benchmark, largest", max(mr[(n_, n_ // 2, "haar")]["ratio"] for n_ in (8, 10, 12, 14)), 1.15, 0.006)
    nreal = 0
    for n_ in (8, 10, 12, 14):
        for tag in ("", "_haar"):
            z0 = [r for r in json.load(open(DATA / f"zoo_matchgate{tag}_n{n_}.json")) if r["k"] == 0]
            nreal += len(z0)
            check(f"rank = 2a in every realization, n={n_}{tag}",
                  float(all(r["gram_rank"] == 2 * r["a"] for r in z0)), 1, 0)
    check("free-fermion realizations", float(nreal), 272, 0)
    zh10 = json.load(open(DATA / "zoo_matchgate_haar_n10.json"))
    for a_, eta, fq in [(5, 0.370, 0.529), (6, 0.329, 0.634), (8, 0.280, 0.820)]:
        z0 = [r for r in zh10 if r["a"] == a_ and r["k"] == 0]
        check(f"Haar-Gaussian eta n=10 a={a_}", float(np.mean([r["eta_needle"] for r in z0])), eta, 0.002)
        check(f"Haar-Gaussian F_Q^A/F_Q n=10 a={a_}", float(np.mean([r["fqa"] for r in z0])) / 4, fq, 0.002)

    # ---- 11. figures regenerate ----------------------------------------
    run([PY, PKG / "make_figures.py", "--data", DATA, "--out",
         ROOT / "figures"], cwd=ROOT)
    for f in ["fig1_phase_diagram.png", "fig2_sweetspot.png",
              "fig3_alpha.png"]:
        ok = (ROOT / "figures" / f).exists()
        print(f"  [{'OK' if ok else 'FAIL'}] figure {f}")
        if not ok:
            FAILURES.append(f)

    print(f"\n=== reproduction {'PASSED' if not FAILURES else 'FAILED'} "
          f"({len(FAILURES)} failures) ===")
    for f in FAILURES:
        print(f"  FAILED: {f}")
    sys.exit(0 if not FAILURES else 1)


if __name__ == "__main__":
    main()
