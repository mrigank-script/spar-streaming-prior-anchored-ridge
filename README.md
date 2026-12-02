# Streaming Prior-Anchored Ridge (SPAR)

[![arXiv](https://img.shields.io/badge/arXiv-2611.14586-b31b1b.svg)](https://arxiv.org/abs/2611.14586)

Closed-form streaming heads for drifting data streams: a ridge solve anchored
to a prior, with two quantities the method calibrates online from its own
residuals: the anchor strength and the forgetting window. The repository also
contains the formalization of the proof core in Lean 4.

This is the companion code for the JMLR manuscript in `paper/jmlr/`
(`paper/jmlr/main.tex`, built with `paper/jmlr/build.cmd`). Every number and
figure in the paper is machine-printed into `results/` by the scripts below.
The combined preprint, main text plus online appendix, is at
<https://arxiv.org/abs/2611.14586>.

Version 0.2.0; see `CHANGELOG.md` for the upgrade cycle and `VERSION` for the
released version.

## Layout

| Path | Contents |
|---|---|
| `core/` | math primitives: metrics, features (stats/lag/FFT/LRU), LRU scan, ridge, alignment |
| `dataio/` | data loaders: synthetic drift suite, finance panels, BCI IV (2a/2b), time-series panels |
| `runner/` | streaming arms (RLS, re-anchoring, spectral anchor), classifier head, live trigger loop |
| `scripts/` | benchmarks, experiments, and the reproducibility driver |
| `results/` | every table and figure in the paper, machine-printed from the drivers |
| `theory/lean/` | the Lean 4 formalization (`SparTheorems`) and its build scripts |
| `paper/jmlr/` | the manuscript source (`main.tex`, `appendix.tex`, `appendix_online.tex`) and the JMLR style file |
| `tests/` | pytest suite |

The umbrella package is named `aal` in `pyproject.toml`; SPAR is the method it
contributes. Internal Python/CSV identifiers are frozen for provenance:

| Display name | Meaning | Internal IDs |
|---|---|---|
| SPAR-Pull | main method: anchor strength + forgetting window, variance-floor-subtracted drift inversion (prediction units) | `spar_pull` |
| SPAR-Pull-S | scalar-strength arm | `spar_scalar` |
| SPAR-Pull-D | per-direction-strength eigenbasis head | `spar_diag` |
| SPAR-EG | Hedge composition over leaky-window experts | `spar_eg` |
| SPAR-EG+ | SPAR-EG pool augmented with the SPAR-Pull trajectory | `spar_eg_plus` |
| SPAR-Pull-legacy | parameter-unit strength variants, retained in the CSVs | `spar_kf`, `spar_kf2` |

## 1. Environment

Python 3.12 with the pinned dependencies:

```bash
py -m pip install -r requirements.txt      # Windows launcher
# or: python3 -m pip install -r requirements.txt
```

Float64 is required for the streaming solves and is enabled by the drivers via
`JAX_ENABLE_X64=1`; a CPU runtime is recommended for the fp64 streams. The
backprop-only baselines additionally need a GPU environment — see §6.

This README writes `py` for the Windows launcher; on Linux/macOS/WSL every
command is identical with `python3` in its place.

## 2. Get the data

The synthetic results need no data: the drift suites are generated on the fly
by `make_stream_fac`, and every number in the paper is produced by the drivers
below. The EEG npz cache (`data/eeg_cache/`) is not shipped; regenerate it with
the commands below before rerunning the EEG results. The hourly electricity
panel and the other TSLib files are public downloads placed in `data/ts/` with
the names below.

### Synthetic drift suite (optional, no download)

The paper's synthetic grids call `make_stream_fac` directly and need no files.
`generate_synthetic.py` is a separate, optional generator for the
`dataio.synthetic` npz loader used by a few non-paper experiments:

```bash
py scripts/generate_synthetic.py      # writes data/synthetic/*.npz from pinned seeds
```

### EEG — BCI IV 2a and 2b

```bash
py scripts/download_eeg.py            # moabb: BNCI2014_001 (2a) + BNCI2014_004 (2b)
py scripts/download_eeg_manual.py     # resumable fallback for the slow 2b server
py scripts/export_eeg_npz.py          # writes data/eeg_cache/{2a,2b}/subject*.npz
```

Raw files land in the MNE data directory (`MNE_DATA` env var or the mne config,
default `~/mne_data`) under `MNE-bnci-data/~bci/database/`. The EEG results in
`results/` were produced from a pre-built `data/eeg_cache/`; run the commands
above once to regenerate it, after which the EEG results rerun without the
download.

Session protocol: each subject is a separate run, and the online calibration
starts fresh at the first evaluation trial (anchor strength `rho = 0.1`,
window at `w_min`); the training session supplies only the warm anchor and
residual scale. For 2a the stream is `1test`; for 2b it is `3test` and `4test`
concatenated, so `rho` and `w` run continuously across that boundary.

### Time-series panels — Electricity, Traffic, Weather, ETT, Exchange

Download the well-preprocessed TSLib/Autoformer files once and drop them into
`data/ts/`:

- Google Drive: <https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2>
- Hugging Face: <https://huggingface.co/datasets/thuml/Time-Series-Library>

Place them with the names the loaders expect:

```
data/ts/electricity.csv   data/ts/traffic.csv   data/ts/weather.csv
data/ts/exchange.txt      data/ts/etth1.csv     data/ts/ettm1.csv   (and etth2/ettm2)
```

The paper's real-stream result (`scripts/bench_stream_real.py`) reads
`data/ts/electricity.csv` — the hourly-load panel, 321 clients × 26,304 rows.
The loader accepts either `electricity.csv` or `electricity.txt`.

### Finance (optional, legacy benchmarks)

```bash
py scripts/download_finance.py        # Ken French daily factors + ETF panel
py scripts/download_panel.py          # daily S&P 500 equity panel (yfinance)
```

## 3. Reproduce the paper

One driver runs every stage, and each stage is resumable.

```bash
py scripts/run_all.py --list           # list the pipeline steps
py scripts/run_all.py --steps quick    # verify + aggregate + figures (~2 min)
py scripts/run_all.py                  # the full grid (hours; resumable)
```

Stages: `verify` (exactness checks + sympy identities; exits nonzero on any
failed identity), `factorial` (the grid), `sparkf`/`append` (the appended grid
arms), `aggregate`, `ablation`, `falseesc`, `regret`, `extra` (legacy-strength
ablation, dead-direction / finite-D diagnostics, moving-target decomposition,
sustained-drift sticky floor, transient sweep, real electricity stream, extra
stream sweeps), `ops` (per-step cost — run alone for clean timing), `eeg`,
`bp` (GPU only, §6), `figures` (F1–F2 schematics + F3–F7 data figures).

The revision grid (prediction-unit SPAR, expanded baseline sweeps) and its
ablations:

```bash
py scripts/revision_runs.py --suite grid
py scripts/revision_runs.py --suite ablation
py scripts/summarize_revision.py
```

The real electricity stream (three held-out clients), the random-client
population, the multi-step horizon, the transient sweep, and all numerical
diagnostics:

```bash
py scripts/bench_stream_real.py --clients 11,82,171   # -> results/stream_electricity.csv
py scripts/bench_stream_extra.py                      # random clients -> results/stream_random_clients.csv
py scripts/bench_stream_extra.py --horizon            # h=1,12 -> results/stream_horizon.csv
py scripts/transient_test.py                          # -> results/transient_test.csv
py scripts/diagnostics.py --diag all                  # vff|windup|sgd|coupling|rmt|rankdef|alt_trust|subopt|exactrisk
```

The revision checks added for the theory and robustness sections:

```bash
py scripts/moving_targets.py          # -> results/moving_targets.csv
py scripts/finite_d_conc.py           # -> results/finite_d_conc.csv
py scripts/sustained_drift.py         # -> results/sustained_drift.csv
py scripts/dead_direction.py          # -> results/dead_direction.csv
py scripts/stationary_fixed_point.py  # coupled fixed-point contraction (prints a check)
```

Every command is resumable or deterministic, and each writes the committed CSV
in `results/` that the manuscript cites.

## 4. Build the manuscript

From `paper/jmlr/`:

```bash
build.cmd          # Windows: 4-pass pdflatex + bibtex -> build/main.pdf and build/appendix_online.pdf
bash build.sh      # Linux / macOS / WSL: same build
```

Both scripts create `build/` if it is missing, so the result is always
`paper/jmlr/build/main.pdf` plus the separate `appendix_online.pdf`. The
compiled manuscript PDF also ships with this package. The archived preprint PDF
is the same source built with `\usepackage[preprint]{jmlr2e}`, which drops the
journal line and editor field but keeps the identical layout.

## 5. Lean artifact (optional)

The Lean 4 formalization under `theory/lean/SparTheorems/` builds directly with
`lake` (111 proved theorem/lemma declarations, 9 non-vacuity witnesses in
`NonVacuity.lean`, no `sorry` or custom axioms):

```bash
cd theory/lean
lake exe cache get
lake build
lake env lean SparTheorems/TestAx.lean   # prints axiom dependencies (standard axioms only)
```

Convenience wrappers for copying into a separate directory (`$HOME/SparTheorems`,
overridable via `SPAR_PROJECT`) are also provided:

```bash
bash theory/lean/build_ogd.sh      # copies sources into $SPAR_PROJECT and runs lake build
bash theory/lean/print_axioms.sh   # runs TestAx.lean inside $SPAR_PROJECT
```

Automated CI runs `lake build`, `axiom-audit`, and `TestAx.lean` on every push
and pull request (`.github/workflows/lean-ci.yml`).

### Paper-to-Lean Correspondence

See [`SCOPE.md`](SCOPE.md) for the full theorem-by-theorem mapping, file:line
locations, formalization boundary, and AI-assistance provenance note. Summary of
headline mappings:

| Paper Claim | Lean Declaration(s) | File | Status |
|---|---|---|---|
| Eq. `(1)` (Pull identity) | `pull_identity`, `pull_identity_general`, `eigenbasis_pull_identity` | `Core.lean` | Formalized |
| Lemma 1 & Theorem 2 (`thm:cadence`) | `lag_invariance`, `refresh_closed_form`, `cycle_lag_assembly`, `refresh_variance_lt`, `refresh_variance_lb` | `Core.lean` | Refresh chain formalized; AR(1) covariance on paper |
| Theorem 3 (`thm:window`) | `window_optimum`, `windowRisk_strictConvexOn`, `windowRisk_global_min`, `deff_sub_plugin`, `debiased_dial_contraction`, `debiased_dial_tendsto` | `Ogd.lean`, `Core.lean` | Mean-field optima, Jensen gap, and contracted dial ($0<\beta<2$) formalized |
| Propositions 5–6 (`prop:conflict`, `prop:minimax`) | `quadratic_calibration`, `optimal_pull_attained`, `pull_inverse`, `minimax_lower`, `safety_threshold` | `Core.lean` | Formalized (minimax monotonicity on paper) |
| Proposition 8(i) (`prop:ocowrap`) | `ogd_regret_segment`, `ogd_regret_box_D`, `ogd_regret_sq_loss_D`, `ogd_regret_sq_loss_D_opt`, `conj_const_diagonal` | `Ogd.lean`, `BoxD.lean`, `Core.lean` | 1D & full $D$-dim squared-loss regret $G_B\sqrt{2DT}$ formalized |
| Proposition 8(ii) (`prop:ocowrap`) | `weighted_sum_sq_le`, `hedge_regret`, `mixLoss_le_mloss`, `hedge_mixture_regret` | `Core.lean`, `Hedge.lean` | Fixed-$\eta$ mixture loss formalized; AdaHedge schedule on paper |
| Proposition 9 (`prop:windup`) | `diagonal_resolvent`, `anchored_det_pos`, `anchored_cond_bound` | `Core.lean` | Eigenbasis conditioning formalized; general PSD on paper |
| Theorem 10 (`thm:rmt`) | `de_collapse` | `Core.lean` | Renormalization identity formalized; DE convergence on paper |
| Theorem 11 (`thm:closedloop`) | `joint_rate_lt_one`, `joint_step`, `joint_geometric`, `joint_tracking`, `joint_tracking_triangular`, `smooth_effdim_lipschitz_sum` | `Coupled.lean`, `Core.lean` | Abstract $2\times 2$ contraction formalized; SPAR map wiring & Part (iii) on paper |

Scope note: probabilistic concentration (Proposition 7), RMT convergence (Theorem
10, Corollary 19), Davis--Kahan bounds, Markov/Lyapunov ergodicity (Propositions
21–22), and the derivation linking SPAR's clipped empirical maps to the abstract
linear bounds in `Coupled.lean` remain pen-and-paper (see [`SCOPE.md`](SCOPE.md)).
LLM assistants (GLM-5.3, DeepSeek V4.1 Flash, Gemini 4 Hydrogen) assisted with
Lean 4 proof drafting under author design and verification.

## 6. GPU backprop baselines (optional)

The BP reference arms (EEGNet-lite, causal WiSE-FT) run on a WSL GPU venv:

```bash
wsl -e bash scripts/run_bp_tta_2a.sh
wsl -e bash scripts/run_bp_tta_2b.sh
```

Set `BP_PYTHON` to the venv interpreter (default `python3`); the GPU extras are
in `requirements-wsl.txt`. On Windows, do not call `moabb` downloads directly
(path-sanitizer bug); the loader self-heals.

## 7. Tests

```bash
py -m pytest tests -q        # Windows
python3 -m pytest tests -q   # Linux / macOS
```

All tests pass; the EEG-specific cases skip automatically when `mne` or
`pyriemann` is not installed.

## 8. License

Released under the MIT License; see [`LICENSE`](LICENSE). The manuscript text
under `paper/jmlr/` follows the JMLR publication license (CC-BY) on publication.
