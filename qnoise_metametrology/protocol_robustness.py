#!/usr/bin/env python
"""Robustness of the finite-shot protocol (noise_recovery.py) to four effects.

  bias      : finite-difference bias of the calibration (delta = 0.1) and of
              the linear inversion (theta_sig = 0.05), at infinite shots.
  asym      : asymmetric readout error (P(1|0) = q0, P(0|1) = q1) against the
              symmetric bit flip of equal contrast.
  threshold : shots per setting needed for identification, simulated on a
              fine grid and compared with two Gaussian pairwise estimates
              (known references: Chernoff exponent; estimated references).
  depol     : single-qubit depolarizing noise of probability p on every qubit
              after every Clifford+T block, by exact density-matrix evolution.

For G^2 = 1 the encoded state is cos(th) u0 - i sin(th) u_mu, so every Pauli
expectation is exactly

    x(th) = cos^2(th) x0 + sin^2(th) x1 + sin(th) cos(th) s,          (*)

with x0, x1 the expectations in u0, u_mu and s the response.  The same form
holds after any linear noise channel, which is how the depolarizing run is
organised: the 2n+1 operators |0><0|, |g_i><g_i|, |g_i><0| are evolved once.

Usage (writes protocol_<part>_n{n}_a{a}.json in the working directory):
  python protocol_robustness.py --selftest
  python protocol_robustness.py --part bias
  python protocol_robustness.py --part depol --p 0.003
"""

import argparse
import json
import time

import numpy as np
from scipy.stats import norm

from noise_recovery import (circuit_states, exact_features, measure,
                            pauli_weights, run_trials)
from prototype_phase_diagram import pauli_coeffs, qfi_from_states, reduced_density

DELTA, THETA_SIG = 0.1, 0.05


# ------------------------------------------------- exact decomposition (*)

def parts_from_states(u0, u_mu, n, a):
    """x0 (D,), x1 (m, D), s (m, D) of Eq. (*) for a noiseless circuit."""
    x0 = exact_features(u0, n, a)
    x1 = np.array([exact_features(u, n, a) for u in u_mu])
    r = np.sqrt(0.5)
    s = np.array([exact_features(r * u0 - 1j * r * u, n, a)
                  - exact_features(r * u0 + 1j * r * u, n, a) for u in u_mu])
    return x0, x1, s


def feat_from_parts(x0, x1, s):
    def feat(mu, th):
        c, sn = np.cos(th), np.sin(th)
        return c * c * x0 + sn * sn * x1[mu] + sn * c * s[mu]
    return feat


# ------------------------------------------------------------------- bias

def part_bias(n, a, seeds, t_list):
    """Infinite-shot bias.  Calibration: (x(d) - x(-d)) / 2d = s sin(2d)/2d
    exactly.  Inversion: (x(th) - x(0)) / s_cal at the best setting."""
    k_cal = np.sin(2 * DELTA) / (2 * DELTA)
    recs = []
    for t in t_list:
        for seed in range(seeds):
            _, u0, u_mu = circuit_states(n, t, a, seed)
            x0, x1, s = parts_from_states(u0, u_mu, n, a)
            feat = feat_from_parts(x0, x1, s)
            for mu in range(len(u_mu)):
                cal = (feat(mu, DELTA) - feat(mu, -DELTA)) / (2 * DELTA)
                assert np.abs(cal - k_cal * s[mu]).max() < 1e-12
                j = int(np.argmax(np.abs(cal)))
                if abs(cal[j]) < 1e-9:          # invisible generator
                    continue
                th_hat = (feat(mu, THETA_SIG) - x0)[j] / cal[j]
                recs.append(dict(
                    t=t, seed=seed, mu=mu, s_best=float(s[mu, j]),
                    rel_bias=float(th_hat / THETA_SIG - 1),
                    even_term=float(np.sin(THETA_SIG) ** 2 * (x1[mu, j] - x0[j])
                                    / (cal[j] * THETA_SIG))))
    odd = np.sin(2 * THETA_SIG) / (2 * THETA_SIG) / k_cal - 1
    summ = []
    for t in t_list:
        b = np.array([r["rel_bias"] for r in recs if r["t"] == t])
        summ.append(dict(t=t, n_visible=len(b),
                         median_abs=float(np.median(np.abs(b))),
                         p90_abs=float(np.percentile(np.abs(b), 90)),
                         max_abs=float(np.abs(b).max())))
        print(f"t={t:2d}: visible {len(b):3d}  |bias| median {summ[-1]['median_abs']:.4f} "
              f"p90 {summ[-1]['p90_abs']:.4f} max {summ[-1]['max_abs']:.4f}")
    return dict(delta=DELTA, theta_sig=THETA_SIG, calibration_factor=float(k_cal),
                odd_term_rel_bias=float(odd), summary=summ, records=recs)


# ------------------------------------------------------ asymmetric readout

def measure_asym(x_true, weights, S, q, rng):
    """Readout with P(1|0) = q0, P(0|1) = q1 on every measured qubit.  A +-1
    outcome z is read as z' with E[z'] = lam z + beta, lam = 1 - q0 - q1,
    beta = q1 - q0, so a Pauli string mixes with its sub-strings:
    <P>' = sum_{T' subset supp P} lam^|T'| beta^(|P| - |T'|) <P_T'>."""
    q0, q1 = q
    lam, beta = 1.0 - q0 - q1, q1 - q0
    M = np.array([[1, 0, 0, 0], [beta, lam, 0, 0],
                  [beta, 0, lam, 0], [beta, 0, 0, lam]], float)
    a = int(round(np.log(len(x_true)) / np.log(4)))
    T = x_true.reshape((4,) * a)
    for ax in range(a):
        T = np.moveaxis(np.tensordot(M, T, axes=(1, ax)), 0, ax)
    x = T.reshape(-1)
    sig = np.sqrt(np.clip(1.0 - x ** 2, 0.0, 1.0) / S)
    return x + rng.normal(0.0, 1.0, x.shape) * sig


def part_asym(n, a, seeds, t_list, n_trials=60):
    models = {"sym_0.02": (0.02, 0.02), "asym_0.005_0.035": (0.005, 0.035),
              "asym_0_0.04": (0.0, 0.04)}
    S_list = [10000, 100000]
    recs = []
    for t in t_list:
        agg = {}
        for seed in range(seeds):
            _, u0, u_mu = circuit_states(n, t, a, seed)
            feat = feat_from_parts(*parts_from_states(u0, u_mu, n, a))
            for name, q in models.items():
                rng = np.random.default_rng([seed, t, a, 77])  # common numbers
                res = run_trials(feat, len(u_mu), pauli_weights(a), S_list, [q],
                                 rng, DELTA, THETA_SIG, n_trials, measure_asym)
                for (S, _), v in res.items():
                    agg.setdefault((name, S), []).append(v)
        for (name, S), vals in agg.items():
            recs.append(dict(t=t, model=name, q0=models[name][0], q1=models[name][1],
                             S=S, trials=n_trials * seeds,
                             p_identify=float(np.mean([v[0] for v in vals])),
                             p_identify_sd=float(np.std([v[0] for v in vals])),
                             rel_err_theta=float(np.median([v[1] for v in vals]))))
            print(f"t={t:2d} {name:18s} S={S:6d}: P_id {recs[-1]['p_identify']:.3f} "
                  f"err {recs[-1]['rel_err_theta']:.3f}", flush=True)
    return recs


# ---------------------------------------------------------- shot threshold

def pair_predictions(x0, x1, s, S, eps=0.1):
    """Gaussian estimates for one circuit.  R_mu = k s_mu are the calibrated
    responses; per-shot variance of one estimated entry is
    v_j = [(1 - x(+d)^2) + (1 - x(-d)^2)] / (4 d^2).
    Returns (chernoff shots for union error eps with known references,
             predicted success of nearest-reference identification at S)."""
    m = len(s)
    feat = feat_from_parts(x0, x1, s)
    k = np.sin(2 * DELTA) / (2 * DELTA)
    R = k * s[:, 1:]
    v = np.array([(2 - feat(mu, DELTA) ** 2 - feat(mu, -DELTA) ** 2)[1:]
                  / (4 * DELTA ** 2) for mu in range(m)])
    d2min, succ = np.inf, []
    for nu in range(m):                     # true generator
        ok = 1.0
        for mu in range(m):
            if mu == nu:
                continue
            D = R[nu] - R[mu]
            d2 = float(np.sum(D ** 2 / v[nu]))      # Mahalanobis, one shot
            d2min = min(d2min, d2)
            # estimated references: signal, reference nu and reference mu all
            # carry independent noise of variance v/S (unweighted distance)
            sg = v[nu] / S
            z = np.sum(D ** 2) / np.sqrt(8 * np.sum(D ** 2 * sg)
                                         + 12 * np.sum(sg ** 2))
            ok *= norm.cdf(z)
        succ.append(ok)
    chern = 8 * np.log((m - 1) / (2 * eps)) / d2min if d2min > 1e-12 else np.inf
    return float(chern), float(np.mean(succ))


def crossing(Ss, Ps, level):
    i = int(np.argmax(np.asarray(Ps) >= level))
    if Ps[i] < level:
        return float("nan")
    if i == 0:
        return float(Ss[0])
    return float(10 ** np.interp(level, [Ps[i - 1], Ps[i]],
                                 np.log10([Ss[i - 1], Ss[i]])))


def part_threshold(n, a, seeds, t_list, n_trials=40):
    S_grid = [int(round(10 ** e)) for e in np.arange(2.5, 4.76, 0.25)]
    out = []
    for t in t_list:
        sim, pred, chern = [], [], []
        for seed in range(seeds):
            _, u0, u_mu = circuit_states(n, t, a, seed)
            x0, x1, s = parts_from_states(u0, u_mu, n, a)
            rng = np.random.default_rng([seed, t, a, 55])
            res = run_trials(feat_from_parts(x0, x1, s), len(u_mu),
                             pauli_weights(a), S_grid, [0.0], rng, DELTA,
                             THETA_SIG, n_trials)
            sim.append([res[(S, 0.0)][0] for S in S_grid])
            pp = [pair_predictions(x0, x1, s, S) for S in S_grid]
            pred.append([p[1] for p in pp])
            chern.append(pp[0][0])
        sim, pred = np.mean(sim, 0), np.mean(pred, 0)
        rec = dict(t=t, S_grid=S_grid, p_sim=sim.tolist(), p_pred=pred.tolist())
        rec.update(chernoff_known_refs=[float(c) for c in chern],
                   S50_sim=crossing(S_grid, sim, 0.5), S90_sim=crossing(S_grid, sim, 0.9),
                   S50_pred=crossing(S_grid, pred, 0.5), S90_pred=crossing(S_grid, pred, 0.9))
        out.append(rec)
        fin = [c for c in chern if np.isfinite(c)]
        print(f"t={t:2d}: S50 sim {rec['S50_sim']:.0f} pred {rec['S50_pred']:.0f} | "
              f"S90 sim {rec['S90_sim']:.0f} pred {rec['S90_pred']:.0f} | "
              f"Chernoff(known refs, eps=0.1) median {np.median(fin) if fin else np.inf:.0f} "
              f"({len(fin)}/{len(chern)} circuits full rank)", flush=True)
    return out


# ----------------------------------------------------------- depolarizing

def depolarize(O, n, p):
    """(1 - p) O + p (I/2 (x) Tr_i O) on every qubit i, in place, for a
    batch O of shape (B, 2^n, 2^n)."""
    T = O.reshape((O.shape[0],) + (2,) * (2 * n))
    for i in range(n):
        V = np.moveaxis(T, (1 + n - 1 - i, 1 + n + n - 1 - i), (-2, -1))
        mix = 0.5 * p * (V[..., 0, 0] + V[..., 1, 1])
        V *= 1 - p
        V[..., 0, 0] += mix
        V[..., 1, 1] += mix
    return O


def evolve_operators(blocks, n, p):
    """Evolve |0><0|, |g_i><g_i|, |g_i><0| (g_i = bit i flipped) through the
    blocks with depolarizing noise after each block."""
    from qiskit.quantum_info import Operator
    d = 2 ** n
    O = np.zeros((2 * n + 1, d, d), complex)
    O[0, 0, 0] = 1.0
    for i in range(n):
        O[1 + i, 1 << i, 1 << i] = 1.0
        O[1 + n + i, 1 << i, 0] = 1.0
    idx = np.arange(d)
    for circ, tqs in blocks:
        U = Operator(circ).data
        for q in tqs:
            U = np.exp(1j * np.pi / 4 * ((idx >> q) & 1))[:, None] * U
        O = np.matmul(np.matmul(U, O), U.conj().T)
        if p > 0:
            O = depolarize(np.ascontiguousarray(O), n, p)
    return O


def op_features(O, n, a):
    """Pauli expectations on A = qubits 0..a-1 of an operator on n qubits."""
    T = O.reshape(2 ** (n - a), 2 ** a, 2 ** (n - a), 2 ** a)
    rho = np.einsum("eiej->ij", T)
    return pauli_coeffs(rho, a).reshape(-1) * 2 ** a, rho


def noisy_parts(blocks, n, a, p):
    """x0, x1, s of Eq. (*) for the noisy circuit, plus rho_A and d rho_A for
    the generator X_0 (dictionary order: X_0, Y_0, X_1, Y_1, ...)."""
    O = evolve_operators(blocks, n, p)
    x0, rho0 = op_features(O[0], n, a)
    x1, s, drho = [], [], None
    for i in range(n):
        xg, _ = op_features(O[1 + i], n, a)
        K = O[1 + n + i]
        cx, dr = op_features(-1j * K + 1j * K.conj().T, n, a)   # X_i
        cy, _ = op_features(K + K.conj().T, n, a)               # Y_i
        if i == 0:
            drho = dr
        x1 += [xg.real, xg.real]
        s += [cx.real, cy.real]
    return x0.real, np.array(x1), np.array(s), rho0, drho


def clean_rho(u0, ux, n, a):
    """rho_A and d rho_A for the generator X_0 from the state vectors
    (d rho = rho(pi/4) - rho(-pi/4) by Eq. (*))."""
    r = np.sqrt(0.5)
    return (reduced_density(u0, n, a),
            reduced_density(r * u0 - 1j * r * ux, n, a)
            - reduced_density(r * u0 + 1j * r * ux, n, a))


def part_depol(n, a, seeds, t_list, p, n_trials=60):
    S_list, q_list = [10000, 100000], [0.0, 0.02]
    recs = []
    for t in t_list:
        agg, extra = {}, []
        for seed in range(seeds):
            blocks, u0, u_mu = circuit_states(n, t, a, seed)
            c0, c1, s_clean = parts_from_states(u0, u_mu, n, a)
            if p > 0:
                x0, x1, s, rho, drho = noisy_parts(blocks, n, a, p)
            else:                       # noiseless reference, same trials
                x0, x1, s = c0, c1, s_clean
                rho, drho = clean_rho(u0, u_mu[0], n, a)
            fqa = qfi_from_states(rho, drho)
            sx = s[0][1:]
            twoq = sum(c.num_nonlocal_gates() for c, _ in blocks)
            nrm = np.linalg.norm(s_clean, axis=1)
            vis = nrm > 1e-9
            extra.append(dict(
                fqa=float(fqa),
                eta_needle=float((sx ** 2).max() / fqa) if fqa > 1e-12 else 0.0,
                contrast=float(np.mean(np.linalg.norm(s, axis=1)[vis] / nrm[vis])),
                gram_rank=int(np.linalg.matrix_rank(s, tol=1e-6)),
                twoq_per_block=twoq / len(blocks), blocks=len(blocks)))
            rng = np.random.default_rng([seed, t, a, 99])
            res = run_trials(feat_from_parts(x0, x1, s), len(s),
                             pauli_weights(a), S_list, q_list, rng, DELTA,
                             THETA_SIG, n_trials)
            for k, v in res.items():
                agg.setdefault(k, []).append(v)
        mean = lambda key: float(np.mean([e[key] for e in extra]))
        for (S, q), vals in agg.items():
            recs.append(dict(
                n=n, a=a, t=t, p=p, S=S, q=q, blocks=extra[0]["blocks"],
                trials=n_trials * seeds,
                expected_faults=p * n * extra[0]["blocks"],
                p_identify=float(np.mean([v[0] for v in vals])),
                rel_err_theta=float(np.median([v[1] for v in vals])),
                fqa=mean("fqa"), eta_needle=mean("eta_needle"),
                contrast=mean("contrast"), gram_rank=mean("gram_rank"),
                twoq_per_block=mean("twoq_per_block")))
        r = [x for x in recs if x["t"] == t and x["S"] == 10000 and x["q"] == 0.0][0]
        print(f"p={p} t={t:2d}: faults {r['expected_faults']:.2f} contrast {r['contrast']:.3f} "
              f"F_Q^A {r['fqa']:.3f} eta {r['eta_needle']:.3f} "
              f"P_id {r['p_identify']:.3f} err {r['rel_err_theta']:.3f}", flush=True)
    return recs


# ---------------------------------------------------------------- selftest

def selftest():
    n, a, t, seed = 6, 3, 4, 1
    blocks, u0, u_mu = circuit_states(n, t, a, seed)
    x0, x1, s = parts_from_states(u0, u_mu, n, a)
    feat = feat_from_parts(x0, x1, s)
    # 1. decomposition (*) reproduces the state-vector expectations
    for mu, th in ((0, 0.1), (5, -0.37), (11, 1.2)):
        ref = exact_features(np.cos(th) * u0 - 1j * np.sin(th) * u_mu[mu], n, a)
        assert np.abs(feat(mu, th) - ref).max() < 1e-12
    # 2. operator evolution at p = 0 equals the state-vector path
    y0, y1, ys, rho, drho = noisy_parts(blocks, n, a, 0.0)
    assert max(np.abs(y0 - x0).max(), np.abs(y1 - x1).max(),
               np.abs(ys - s).max()) < 1e-10
    r0, dr0 = clean_rho(u0, u_mu[0], n, a)
    assert max(np.abs(rho - r0).max(), np.abs(drho - dr0).max()) < 1e-10
    # 3. depolarizing channel: trace preserving, p = 1 on all qubits -> I/d
    rng = np.random.default_rng(0)
    A = rng.normal(size=(1, 8, 8)) + 1j * rng.normal(size=(1, 8, 8))
    B = depolarize(A.copy(), 3, 0.3)
    assert abs(np.trace(B[0]) - np.trace(A[0])) < 1e-12
    C = depolarize(A.copy(), 3, 1.0)
    assert np.abs(C[0] - np.trace(A[0]) * np.eye(8) / 8).max() < 1e-12
    #    and it equals the Kraus form (1 - 3p/4) O + (p/4) sum_P P O P
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0, -1.0]).astype(complex)
    p = 0.3
    ref = A[0]
    for i in range(3):
        acc = (1 - 0.75 * p) * ref
        for P in (X, Y, Z):
            full = np.kron(np.kron(np.eye(2 ** (2 - i)), P), np.eye(2 ** i))
            acc = acc + 0.25 * p * full @ ref @ full
        ref = acc
    assert np.abs(B[0] - ref).max() < 1e-12
    # 4. asymmetric readout: reduces to the symmetric shrink when q0 = q1,
    #    and matches a direct confusion-matrix calculation on one qubit
    w = pauli_weights(a)
    big = 10 ** 14
    sym = measure_asym(x0, w, big, (0.03, 0.03), np.random.default_rng(1))
    assert np.abs(sym - (1 - 0.06) ** w * x0).max() < 1e-6
    pz = 0.7                                   # P(outcome 0) = (1 + <Z>)/2
    q0, q1 = 0.01, 0.08
    z_read = (pz * (1 - q0) + (1 - pz) * q1) - (pz * q0 + (1 - pz) * (1 - q1))
    one = measure_asym(np.array([1.0, 0.0, 0.0, 2 * pz - 1]), np.array([0, 1, 1, 1]),
                       big, (q0, q1), np.random.default_rng(2))
    assert abs(one[3] - z_read) < 1e-6 and abs(one[1] - (q1 - q0)) < 1e-6
    print("selftest PASSED (4 checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--part", choices=["bias", "asym", "threshold", "depol"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--a", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--t", type=int, nargs="*", default=[0, 2, 6, 12, 16, 32])
    ap.add_argument("--p", type=float, default=0.003)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    t0 = time.time()
    n, a = args.n, args.a
    if args.part == "bias":
        out = part_bias(n, a, args.seeds, args.t)
    elif args.part == "asym":
        out = part_asym(n, a, args.seeds, args.t)
    elif args.part == "threshold":
        out = part_threshold(n, a, args.seeds, args.t)
    else:
        out = part_depol(n, a, args.seeds, args.t, args.p)
    tag = f"protocol_{args.part}_n{n}_a{a}" + (f"_p{args.p}" if args.part == "depol" else "")
    json.dump(out, open(f"{tag}.json", "w"), indent=1)
    print(f"-> {tag}.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
