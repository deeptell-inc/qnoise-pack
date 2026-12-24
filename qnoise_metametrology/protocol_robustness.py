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
  dthresh   : the identification threshold and the estimation error under
              that noise, on a fine grid of shot counts.  --depth D replaces
              the global Clifford blocks by D brickwork layers of two-qubit
              Cliffords; --gate-q places the noise at the two-qubit gates.
  contrast  : the contrast, F_Q^A and eta_needle under noise without shot
              noise, at other sizes (--gens restricts the generators that
              are evolved) and with the noise placed after every two-qubit
              gate on its two qubits (--gate-q) instead of after every block.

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
  python protocol_robustness.py --part dthresh --p 0.01 --t 6 12 16
  python protocol_robustness.py --part contrast --n 12 --a 6 --seeds 4 --t 6 16 --gens 0 3 8 11 --p 0.01
  python protocol_robustness.py --part contrast --seeds 4 --t 6 16 --gens 0 3 6 9 --gate-q 0.001
  python protocol_robustness.py --part dthresh --depth 4 --t 6 --gate-q 0.001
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

def depolarize(O, n, p, qubits=None):
    """(1 - p) O + p (I/2 (x) Tr_i O) on every qubit i (or on those in
    `qubits`), in place, for a batch O of shape (B, 2^n, 2^n)."""
    T = O.reshape((O.shape[0],) + (2,) * (2 * n))
    for i in (range(n) if qubits is None else qubits):
        V = np.moveaxis(T, (1 + n - 1 - i, 1 + n + n - 1 - i), (-2, -1))
        mix = 0.5 * p * (V[..., 0, 0] + V[..., 1, 1])
        V *= 1 - p
        V[..., 0, 0] += mix
        V[..., 1, 1] += mix
    return O


def apply_gate(O, n, G, qs):
    """G O G^dagger for a gate G on the qubits qs (first qubit = least
    significant index of G), for a batch O of shape (B, 2^n, 2^n)."""
    k = len(qs)
    T = O.reshape((O.shape[0],) + (2,) * (2 * n))
    Gt = np.asarray(G).reshape((2,) * (2 * k))
    for off, M in ((1, Gt), (1 + n, Gt.conj())):
        ax = [off + n - 1 - q for q in reversed(qs)]
        T = np.moveaxis(np.tensordot(M, T, axes=(list(range(k, 2 * k)), ax)),
                        list(range(k)), ax)
    return np.ascontiguousarray(T).reshape(O.shape)


def evolve_operators(blocks, n, p, gens=None, gate_q=0.0):
    """Evolve |0><0|, |g_i><g_i|, |g_i><0| (g_i = bit i flipped, i in gens)
    through the blocks with depolarizing noise of probability p on every
    qubit after each block.  With gate_q > 0 the blocks are applied gate by
    gate, with depolarizing noise of probability gate_q on the two qubits of
    every two-qubit gate."""
    from qiskit.quantum_info import Operator
    gens = list(range(n)) if gens is None else list(gens)
    d, m = 2 ** n, len(gens)
    O = np.zeros((2 * m + 1, d, d), complex)
    O[0, 0, 0] = 1.0
    for k, i in enumerate(gens):
        O[1 + k, 1 << i, 1 << i] = 1.0
        O[1 + m + k, 1 << i, 0] = 1.0
    idx = np.arange(d)
    pend = [np.eye(2, dtype=complex) for _ in range(n)]   # single-qubit gates
    for circ, tqs in blocks:                              # not yet applied
        if gate_q > 0:
            for inst in circ.data:
                qs = [circ.find_bit(b).index for b in inst.qubits]
                G = Operator(inst.operation).data
                if len(qs) == 1:
                    pend[qs[0]] = G @ pend[qs[0]]
                    continue
                O = apply_gate(O, n, G @ np.kron(pend[qs[1]], pend[qs[0]]), qs)
                pend[qs[0]], pend[qs[1]] = np.eye(2, dtype=complex), np.eye(2, dtype=complex)
                O = depolarize(O, n, gate_q, qs)
            for q in tqs:
                pend[q] = np.diag([1.0, np.exp(1j * np.pi / 4)]) @ pend[q]
        else:
            U = Operator(circ).data
            for q in tqs:
                U = np.exp(1j * np.pi / 4 * ((idx >> q) & 1))[:, None] * U
            O = np.matmul(np.matmul(U, O), U.conj().T)
        if p > 0:
            O = depolarize(np.ascontiguousarray(O), n, p)
    for q in range(n):
        if gate_q > 0:
            O = apply_gate(O, n, pend[q], [q])
    return O


def op_features(O, n, a):
    """Pauli expectations on A = qubits 0..a-1 of an operator on n qubits."""
    T = O.reshape(2 ** (n - a), 2 ** a, 2 ** (n - a), 2 ** a)
    rho = np.einsum("eiej->ij", T)
    return pauli_coeffs(rho, a).reshape(-1) * 2 ** a, rho


def noisy_parts(blocks, n, a, p, gens=None, gate_q=0.0):
    """x0, x1, s of Eq. (*) for the noisy circuit, plus rho_A and d rho_A for
    the first generator (dictionary order: X_i, Y_i for i in gens; all
    qubits by default, so that the first generator is X_0)."""
    O = evolve_operators(blocks, n, p, gens, gate_q)
    m = (O.shape[0] - 1) // 2
    x0, rho0 = op_features(O[0], n, a)
    x1, s, drho = [], [], None
    for i in range(m):
        xg, _ = op_features(O[1 + i], n, a)
        K = O[1 + m + i]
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


def part_dthresh(n, a, seeds, t_list, p, n_trials=40, depth=0, gate_q=0.0):
    """Identification threshold and estimation error under the noise of
    part_depol, on a fine shot grid (own trials: generator tag 77).  With
    depth > 0 the blocks are local (circuit_states), with gate_q > 0 the
    noise sits at the two-qubit gates (evolve_operators)."""
    S_grid = [int(round(10 ** e)) for e in np.arange(2.5, 5.51, 0.25)]
    out = []
    for t in t_list:
        pid, err, con, ext = [], [], [], []
        for seed in range(seeds):
            blocks, u0, u_mu = circuit_states(n, t, a, seed, depth)
            x0, x1, s = c0, c1, sc = parts_from_states(u0, u_mu, n, a)
            rho, drho = clean_rho(u0, u_mu[0], n, a)
            if p > 0 or gate_q > 0:
                x0, x1, s, rho, drho = noisy_parts(blocks, n, a, p, None, gate_q)
            nrm = np.linalg.norm(sc, axis=1)
            vis = nrm > 1e-9
            con.append(float(np.mean(np.linalg.norm(s, axis=1)[vis] / nrm[vis])))
            fqa = qfi_from_states(rho, drho)
            ext.append([np.linalg.matrix_rank(sc, tol=1e-6), fqa,
                        (s[0][1:] ** 2).max() / fqa if fqa > 1e-12 else 0.0,
                        sum(c.num_nonlocal_gates() for c, _ in blocks)])
            rng = np.random.default_rng([seed, t, a, 77] + ([depth] if depth else []))
            res = run_trials(feat_from_parts(x0, x1, s), len(s),
                             pauli_weights(a), S_grid, [0.0], rng, DELTA,
                             THETA_SIG, n_trials)
            pid.append([res[(S, 0.0)][0] for S in S_grid])
            err.append([res[(S, 0.0)][1] for S in S_grid])
        pid, err = np.mean(pid, 0), np.median(err, 0)
        rec = dict(n=n, a=a, t=t, p=p, trials=n_trials * seeds, S_grid=S_grid,
                   p_identify=pid.tolist(), rel_err_theta=err.tolist(),
                   contrast=float(np.mean(con)),
                   S50=crossing(S_grid, pid, 0.5), S90=crossing(S_grid, pid, 0.9))
        if depth or gate_q > 0:
            ext = np.array(ext, float)
            rec.update(depth=depth, gate_q=gate_q, gram_rank=ext[:, 0].tolist(),
                       fqa=float(ext[:, 1].mean()), eta_needle=float(ext[:, 2].mean()),
                       twoq_gates=float(ext[:, 3].mean()))
        out.append(rec)
        print(f"p={p} q={gate_q} d={depth} t={t:2d}: contrast {rec['contrast']:.3f} "
              f"S50 {rec['S50']:.0f} S90 {rec['S90']:.0f}"
              + (f" rank {ext[:, 0].mean():.1f} 2q gates {ext[:, 3].mean():.0f}"
                 if depth or gate_q > 0 else ""), flush=True)
    return out


def part_contrast(n, a, seeds, t_list, p, gens=None, gate_q=0.0):
    """Contrast, F_Q^A and eta_needle under noise against the noiseless
    values of the same circuits, without shot noise."""
    out = []
    for t in t_list:
        rows = []
        for seed in range(seeds):
            blocks, u0, u_mu = circuit_states(n, t, a, seed)
            sel = list(range(n)) if gens is None else list(gens)
            rows_sel = [2 * i + k for i in sel for k in (0, 1)]
            sc = parts_from_states(u0, u_mu, n, a)[2][rows_sel]
            _, _, s, rho, drho = noisy_parts(blocks, n, a, p, gens, gate_q)
            rho0, drho0 = clean_rho(u0, u_mu[2 * sel[0]], n, a)
            fqa, fqa0 = qfi_from_states(rho, drho), qfi_from_states(rho0, drho0)
            nrm = np.linalg.norm(sc, axis=1)
            vis = nrm > 1e-9
            rows.append(dict(
                contrast=float(np.mean(np.linalg.norm(s, axis=1)[vis] / nrm[vis])),
                fqa=float(fqa), fqa_clean=float(fqa0),
                eta_needle=float((s[0][1:] ** 2).max() / fqa),
                eta_needle_clean=float((sc[0][1:] ** 2).max() / fqa0),
                twoq_per_block=sum(c.num_nonlocal_gates() for c, _ in blocks) / len(blocks),
                blocks=len(blocks)))
        rec = dict(n=n, a=a, t=t, p=p, gate_q=gate_q, gens=gens, seeds=seeds,
                   **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
        out.append(rec)
        print(f"n={n} t={t:2d} p={p} gate_q={gate_q}: contrast {rec['contrast']:.4f} "
              f"F_Q^A ratio {rec['fqa'] / rec['fqa_clean']:.3f} "
              f"eta {rec['eta_needle']:.3f} ({rec['eta_needle_clean']:.3f}) "
              f"2q gates/block {rec['twoq_per_block']:.1f}", flush=True)
    return out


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
    # 5. gate-by-gate evolution without noise equals the block evolution,
    #    a subset of generators equals the corresponding rows, and noise on a
    #    subset of qubits equals the Kraus form on those qubits
    g0, g1, gs, grho, gdrho = noisy_parts(blocks, n, a, 0.0, gens=[2, 5],
                                           gate_q=1e-300)
    assert max(np.abs(g0 - x0).max(), np.abs(g1 - x1[[4, 5, 10, 11]]).max(),
               np.abs(gs - s[[4, 5, 10, 11]]).max()) < 1e-10
    r2, dr2 = clean_rho(u0, u_mu[4], n, a)
    assert max(np.abs(grho - r2).max(), np.abs(gdrho - dr2).max()) < 1e-10
    B = depolarize(A.copy(), 3, 0.3, [0, 2])
    ref = A[0]
    for i in (0, 2):
        acc = (1 - 0.75 * p) * ref
        for P in (X, Y, Z):
            full = np.kron(np.kron(np.eye(2 ** (2 - i)), P), np.eye(2 ** i))
            acc = acc + 0.25 * p * full @ ref @ full
        ref = acc
    assert np.abs(B[0] - ref).max() < 1e-12
    # 6. local blocks: only nearest-neighbour gates, and the gate-by-gate
    #    operator evolution at zero noise equals the state-vector path
    lb, v0, v_mu = circuit_states(n, t, a, seed, depth=2)
    assert len(lb) == t + 1 and sum(len(q) for _, q in lb) == t
    for circ, _ in lb:
        for inst in circ.data:
            qs = [circ.find_bit(b).index for b in inst.qubits]
            assert len(qs) == 1 or abs(qs[0] - qs[1]) == 1
    z0, z1, zs = parts_from_states(v0, v_mu, n, a)
    w0, w1, ws = noisy_parts(lb, n, a, 0.0, gate_q=1e-300)[:3]
    assert max(np.abs(w0 - z0).max(), np.abs(w1 - z1).max(),
               np.abs(ws - zs).max()) < 1e-10
    print("selftest PASSED (6 checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--part", choices=["bias", "asym", "threshold", "depol",
                                      "dthresh", "contrast"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--a", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--t", type=int, nargs="*", default=[0, 2, 6, 12, 16, 32])
    ap.add_argument("--p", type=float, default=0.003)
    ap.add_argument("--gens", type=int, nargs="*", default=None)
    ap.add_argument("--gate-q", type=float, default=0.0)
    ap.add_argument("--depth", type=int, default=0,
                    help="dthresh: local blocks of this many brickwork layers")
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
    elif args.part == "depol":
        out = part_depol(n, a, args.seeds, args.t, args.p)
    elif args.part == "dthresh":
        p = 0.0 if (args.gate_q > 0 or args.depth) else args.p
        out = part_dthresh(n, a, args.seeds, args.t, p, depth=args.depth,
                           gate_q=args.gate_q)
    else:
        p = 0.0 if args.gate_q > 0 else args.p
        out = part_contrast(n, a, args.seeds, args.t, p, args.gens, args.gate_q)
    tag = f"protocol_{args.part}_n{n}_a{a}"
    if args.part == "dthresh" and (args.depth or args.gate_q > 0):
        tag += (f"_d{args.depth}" if args.depth else "") + (
            f"_q{args.gate_q}" if args.gate_q > 0 else "_p0.0")
    elif args.part in ("depol", "dthresh"):
        tag += f"_p{args.p}"
    elif args.part == "contrast":
        tag += f"_q{args.gate_q}" if args.gate_q > 0 else f"_p{args.p}"
    json.dump(out, open(f"{tag}.json", "w"), indent=1)
    print(f"-> {tag}.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
