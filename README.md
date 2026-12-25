# qnoise-pack

Code, data, and one-command reproduction for:

> **Identifiability and Pauli-setting concentration of metrological signals
> across scrambler families**
> Hikaru Wakaura and Taiki Tanimae (QIRI, Tokyo, 2026)
> arXiv: *to be added upon posting*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21532188.svg)](https://doi.org/10.5281/zenodo.21532188)
Repository: https://github.com/deeptell-inc/qnoise-pack — archived on Zenodo (concept doi:10.5281/zenodo.21532188, resolving to the latest version).

## TL;DR of the paper

For a signal $\theta$ encoded by an unknown generator $G$ and hidden by
sampled $t$-doped Clifford dynamics, we study two calibrated tasks:
*structural identification* of the generator within a probe dictionary
(response Gram matrix; ensemble mean computed exactly by a two-copy twirl
and independent of magic), and the *concentration of sensitivity over Pauli
readout settings*. Numerically over $n = 8$–$18$, the fraction of
sensitivity carried by the best single Pauli setting collapses with $t$
(descriptive mean rate $\alpha = 0.143 \pm 0.014$ over twelve fits; bootstrap
interval $[0.137, 0.149]$; fit-window dependence about 13%) while
identifiability rank fills in — magic simultaneously enables identification
and disperses single-setting sensitivity. A collision-free *operator-level*
branching law with rate $\ln(4/3)/2$ is proven and verified up to
$n = 1000$ as a benchmark for the global operator purity (the closeness of
the fitted needle rate to it is a finite-size effect of the partner
multiplicity, not an asymptotic statement); the visibility-filter step of its transfer to
the accessible statistic and the flatness of every fixed stabilizer readout
family are proven (Propositions 5–6), measured Gram conditioning tracks the
analytic mean scale $2g$, and the remaining open elements (state-level
partner factor, measurement implementation cost, asymptotic rates) are
stated in the manuscript's calibrated claims.

## Quick start

```bash
pip install -e .          # numpy, scipy, matplotlib, qiskit
python reproduce.py       # fast tier (~5-10 min): every number in the paper
python reproduce.py --full   # regenerate 49 of the 81 data sets, then check them (about 15 h)
```

`reproduce.py` re-derives every quoted value from the shipped data and live
verification suites and exits nonzero on any mismatch. All RNG is seeded
(`default_rng([seed, t, a, ...])`), so reruns are deterministic; across
LAPACK builds the recomputed values agree with the shipped ones to
floating-point rounding, not bit for bit.

The full tier first regenerates 49 of the 81 data sets, writing them into
`data/` over the shipped files, and then runs the fast tier on the result
(about 15 h on a 16-core Apple M4 Max). It does not regenerate the other 32:
the matrix-free sweeps at n = 10 to 18 (`lean*.json` other than
`lean2_oneshot_n10.json`), the scrambler-family data (`zoo_*` other than
`zoo_matchgate_haar_*`), `family_oneshot_*`, `fair_budget_n10_a5.json`,
`noise_recovery_*`,
`branchtree_n1000.json`, `results_oneshot_n8_sumx.json`,
`ensemble_alpha_n8.json`, `gram_conditioning_n8_14.json`, `alpha_fits.json`
and `maxw_model.json`.

Measured on that machine, 43 of the 49 regenerated files are byte-identical
to the shipped ones. The other six agree to rounding: relative differences
up to 1e-13 in `lean2_oneshot_n10.json` and `setting_distribution_n10.json`,
up to 3e-9 in the two n = 8 sweeps `results_*_n8_x0.json`, and up to 3e-10
in `alpha_robustness.json`, which is recomputed from the regenerated n = 8
sweep; `resource_frontier_n10_a5.json` differs in its timing field only.
One field is excluded from these figures: `kappa` in the n = 8 sweeps, a
condition number that is rounding noise in the cells where the feature
matrix is singular. No check uses it.

What the fast tier checks:

| block | what | against |
|---|---|---|
| live | Weingarten constant $2g$ vs 300 Haar samples; exact Clifford-point formulas (120/120); branch tree vs dense matrices; occupancy-model $\mathbb{E}[\max w]$, $\mathbb{E}[\sqrt\Pi]$ rates and $M$-sweep | analytic values |
| fits | 12 needle exponents $\alpha$ ($n=8$–$18$), 4 family exponents, 4 purity rates, 3 doping ensembles (T / 4-parallel-T / CCZ), interleaved per-cell $\eta(0)$ deviations and floor ratios, Gram conditioning $\lambda_{\min}/2g$ and $\kappa$ ($n=8$–$14$) | quoted values |
| operator level | branch-tree purity rates at $n = 100$ and $n = 1000$, zero collisions | $\ln(4/3)$ |
| protocol | identifiability rank filling, sweet-spot cell values, noise-recovery table ($P_{\rm id}$, $\hat\theta$ error), implemented-classifier ceiling $\mathbb{E}[\mathrm{rank}\,\Gamma]/m + (1-\mathbb{E}[\mathrm{rank}\,\Gamma]/m)/m$ | quoted values |
| protocol robustness | finite-difference bias, identification thresholds on a fine shot grid against two Gaussian pairwise estimates, asymmetric readout, depolarizing gate noise by exact density-matrix evolution, shot thresholds under that noise on a fine grid, the contrast law at n = 8 and 12, noise placed after every two-qubit gate (contrast and the full protocol), and the protocol with blocks of local gates (`--depth`: brickwork layers of two-qubit Cliffords in place of the global Clifford blocks) at n = 8, 10, 12 (`protocol_robustness.py`) | quoted values |
| scrambler families | brickwork (Haar / Clifford), U(1)-symmetric, and free-fermion + CZ circuits at $n=8$–$14$: light-cone arrival depth, selection rules, Gram rank $=2a$ at the free-fermion point (Proposition 7), decay rates against $-\ln(1-2/n)$ with bootstrap intervals, for brickwork blocks and for Haar-random Gaussian blocks (`matchgate_rates.py`); proof-step checks in `free_fermion_theory.py` | quoted values |
| figures | regenerates the three manuscript figures from data | file existence |

## Layout

```
qnoise_metametrology/   flat modules (run as scripts from this directory)
  prototype_phase_diagram.py   dense pipeline, n <= 8 (QELM budget control)
  prototype_lean.py            matrix-free statevector pipeline, n <= 18
  branch_tree.py               symplectic Heisenberg branch tree, n <= 1000+
  verify_proofs.py             verification suite (Lemma 2 / Proposition 4)
  family_maximization.py       commuting-family classical Fisher + purity
  noise_recovery.py            end-to-end protocol under shot/readout noise
  protocol_robustness.py       bias, shot thresholds, asymmetric readout, gate noise
                               (block and gate level, thresholds under noise)
  scrambler_zoo.py             brickwork / U(1) / free-fermion families
  matchgate_rates.py           free-fermion decay rates with bootstrap intervals
  alpha_robustness.py          bootstrap and fit-window analysis of the alpha fits
  ensemble_alpha.py            doping-convention dependence
  maxw_model.py                idealized occupancy model + M-multiplicity sweep
  make_figures.py              regenerate manuscript figures
data/                   every sweep quoted in the paper (JSON files)
figures/                regenerated by reproduce.py
reproduce.py            the reproduction driver
```

Notes on the data: `lean_oneshot_n18.json` holds eight circuits per cell. Seeds 0-3 are the
original records; seeds 4-7 were appended from
`prototype_lean.py --n 18 --seeds 4 --seed-start 4 --mode oneshot --a 10 --out add10`
(and the same with `--a 12`). `lean2_oneshot_n10.json` supersedes the Gram-rank fields
of `lean_oneshot_n10.json` (eigenvalue-tolerance erratum, documented in the
manuscript SM and caught by `verify_proofs.py check2`).

## Environment

Results shipped here were produced with Python 3.13, numpy 2.5.0,
scipy 1.18.0, qiskit 2.5.0 (macOS). Any Python >= 3.10 with the pinned
minima in `pyproject.toml` should reproduce them to floating-point rounding
(deterministic seeds; no GPU, no sampling beyond seeded RNG).

## License / citation

MIT. If you use this code or data, please cite the paper (`CITATION.cff`).
