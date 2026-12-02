# Formalization Scope and Paper-to-Lean Map

The Lean 4 package under `theory/lean/SparTheorems/` checks the algebraic core,
refresh chain, OGD and Hedge regret bounds, mean-field window convexity, and
abstract coupled contraction of the JMLR manuscript (`paper/jmlr/main.tex`,
arXiv:2611.14586). It builds against pinned Mathlib (`lean-toolchain` and
`lake-manifest.json`) with 111 proved `theorem`/`lemma` declarations, 9
non-vacuity witnesses (`NonVacuity.lean`), no `sorry` or custom axioms, and
transitive axiom logs (`theory/lean/axioms.log`) restricted to
`[propext, Classical.choice, Quot.sound]`.

## Paper-to-Lean Correspondence

Line numbers refer to the files under `theory/lean/SparTheorems/`.

| Paper claim | Content | Lean declaration(s) | Location | Status |
|---|---|---|---|---|
| Eq. `(1)` | Pull identity ($\gamma = 1$ and general) | `pull_identity`, `pull_identity_general` | `Core.lean:102,110` | Formalized |
| Eq. `(1)` (eigenbasis) | Diagonal decoupling; coordinatewise pull | `eigenbasis_solve_coord`, `eigenbasis_pull_identity` | `Core.lean:813,823` | Formalized |
| Lemma 1 (`lem:zerolag`) | Continuous-refresh lag invariance | `lag_invariance` | `Core.lean:307` | Algebraic step formalized; data lag $L = \nu/\omega$ on paper |
| Theorem 2 (`thm:cadence`) | Finite-cadence refresh fixed point, closed form, contraction | `refresh_rate_identity`, `refresh_fixed_point`, `refresh_closed_form`, `refresh_contraction_rate` | `Core.lean:322–357` | Refresh recursion formalized; AR(1) covariance on paper |
| Theorem 2 (moving frame) | Moving-frame reduction, midpoint average, cycle lag | `sum_range_half`, `moving_frame_reduction`, `cycle_midpoint_average`, `cycle_lag_assembly` | `Core.lean:664–712` | Formalized |
| Theorem 2 (variance) | Correlated anchor variance and bounds $\Psi \in [(1-s)^2, 1)$ | `refresh_anchor_variance`, `refresh_variance_form`, `refresh_variance_lt`, `refresh_variance_lb` | `Core.lean:462–528` | Formalized |
| Theorem 3 (`thm:window`) | Cubic optimum, exact risk strict convexity & global min on $(0,2)$ | `window_optimum`, `window_second_deriv_pos`, `windowRisk_hasDerivAt`, `windowRisk_deriv_hasDerivAt`, `windowRisk_strictConvexOn`, `windowRisk_global_min` | `Ogd.lean:277–411` | Cubic and exact mean-field optima formalized; $O(k^2\nu^2 s^2)$ remainder on paper |
| Theorem 3 (variance coeff.) | Exact $d_{\mathrm{eff}}$ vs. mean-field plug-in gap | `deff_sub_plugin`, `deff_sub_plugin_nonneg` | `Core.lean:606,643` | Formalized |
| Theorem 3 (dial dichotomy) | Naive blow-up; debiased contraction ($0 < \beta < 2$) & floor isolation | `naive_dial_no_fixed_point`, `debiased_dial_closed_form`, `debiased_dial_contraction`, `debiased_dial_tendsto`, `debiased_dial_estimator_eq` | `Core.lean:372–435` | Formalized |
| Corollary 4 (`cor:mixed`) | Mixed-drift master law | — | — | Pen-and-paper (Appendix A) |
| Proposition 5 (`prop:conflict`) | Interpolation, oracle dominance, quadratic calibration, $\rho^* = \mu v/c$ | `convex_interp_sq`, `convex_interp_sq_le`, `dominance`, `dominance_strict`, `quadratic_calibration`, `quadratic_calibration_delta`, `optimal_pull_min`, `optimal_pull_attained`, `pull_inverse` | `Core.lean:128–289` | Formalized |
| Proposition 6 (`prop:minimax`) | Lumped minimax lower bound and safety threshold $s(v+c) \le 2v$ | `minimax_lower`, `quadratic_calibration`, `safety_threshold` | `Core.lean:241,175,257` | Core inequality formalized; minimax monotonicity on paper |
| Proposition 7 (`prop:falsealarm`) | Sliding two-scale EMA Freedman bound | — | — | Pen-and-paper (Freedman inequality) |
| Proposition 8(i) (`prop:ocowrap`) | 1D OGD on segment; $D$-dim box OGD instantiated for squared prediction loss with $G_B \sqrt{2DT}$; isotropic comparators | `sq_subgradient`, `ogd_regret_box`, `ogd_regret_segment`, `ogd_regret_box_D`, `sqPredLoss_subgradient`, `normSq_sqPredGrad_le`, `ogd_regret_sq_loss_D`, `ogd_regret_sq_loss_D_opt`, `conj_const_diagonal` | `Ogd.lean:49–221`, `BoxD.lean:177–490`, `Core.lean:941` | Formalized |
| Proposition 8(ii) (`prop:ocowrap`) | $K$-expert mixture convexity and fixed-$\eta$ Hedge mixture regret | `weighted_sum_sq_sub`, `weighted_sum_sq_le`, `exp_neg_le_one_sub_add_sq`, `Zfun_step`, `Zfun_step_bound`, `Zfun_prod_bound`, `hedge_regret`, `mixLoss_le_mloss`, `hedge_mixture_regret` | `Core.lean:145,163`, `Hedge.lean:41–337` | Fixed-$\eta$ mixture loss formalized; anytime AdaHedge schedule on paper |
| Proposition 9 (`prop:windup`) | Anchored resolvent, floor nonsingularity, eigenvalue bracket & $\kappa \le 1 + \mu_{\max}/\rho$ | `pull_matrix_sum_one`, `diagonal_resolvent`, `anchored_det_pos`, `anchored_cond_bound`, `resolvent_trace_effdim` | `Core.lean:747–796` | Eigenbasis matrix identities formalized; general PSD reduction on paper |
| Proposition 23 (`prop:invariance`) | Orthogonal conjugation invariance of trace and determinant | `conj_trace`, `conj_det` | `Core.lean:730,736` | Invariance identities formalized; solve equivariance on paper |
| Theorem 10 (`thm:rmt`) | Finite-window anchor renormalization $\rho_{\mathrm{eff}}$ | `de_collapse` | `Core.lean:842` | Renormalization algebra formalized; DE convergence & Corollary 19 on paper |
| Theorem 11 (`thm:closedloop`) | Coupled $2\times 2$ contraction, geometric decay, tracking radius, pinned/triangular specializations, component Lipschitz bounds | `joint_rate_lt_one`, `joint_step`, `joint_geometric`, `joint_tracking`, `joint_geometric_drift_mode`, `joint_geometric_pinned`, `joint_geometric_triangular`, `joint_tracking_triangular`, `smooth_dim_lipschitz`, `smooth_effdim_lipschitz_sum`, `branch_max_lipschitz` | `Coupled.lean:126–473`, `Core.lean:874–919` | Abstract $2\times 2$ contraction formalized; SPAR maps, $L_{\omega\rho}L_{\rho\omega} < 1$, and Part (iii) on paper |
| Propositions 21–22 & Appendix B | Invariant measure, Lyapunov second moment, MAP/excitation | — | — | Pen-and-paper |

## Scope Boundaries and Limitations

The Lean artifact does not formalize:

- **Probability and concentration**: Freedman's inequality (Proposition 7), stationary AR(1) covariance of the leaky accumulator, and Markov/Lyapunov ergodicity (Propositions 21–22).
- **Random-matrix asymptotics**: Deterministic-equivalent convergence, Stieltjes fixed-point existence/uniqueness, $\Upsilon$, sensitivities, conflict bias, and active-subspace reduction (Theorem 10 and Corollary 19), beyond the scalar collapse identity `de_collapse`.
- **Perturbation and end-to-end map wiring**: Davis--Kahan eigenspace bounds, the anytime AdaHedge learning-rate schedule $\varsigma_t = \sqrt{\ln K / S_t}$ (Lean checks fixed $\eta$), and the derivation showing SPAR's clipped empirical estimators satisfy the abstract linear error inequalities assumed in `Coupled.lean`.

## Non-Vacuity and Axiom Audit

- `theory/lean/SparTheorems/NonVacuity.lean` provides 9 concrete `example : ∃ ...` witnesses showing joint satisfiability of the hypotheses for the main theorems (`pull_identity`, `safety_threshold`, `refresh_variance_lt`/`_lb`, `debiased_dial_contraction`, `windowRisk_global_min`, `ogd_regret_sq_loss_D_opt`, `hedge_mixture_regret`, `de_collapse`, and `joint_tracking`).
- `theory/lean/SparTheorems/TestAx.lean` runs `#print axioms` on 54 declarations; `theory/lean/axioms.log` records that every checked theorem depends only on `[propext, Classical.choice, Quot.sound]`.
- `.github/workflows/lean-ci.yml` runs `lake build`, `axiom-audit`, and `lake env lean SparTheorems/TestAx.lean` on every push and pull request.

## Provenance and AI Assistance

The author designed the method, ran the experiments, and audited all formal theorem statements and proofs. As disclosed in the manuscript acknowledgments (`paper/jmlr/main.tex`), LLM assistants (GLM-5.3, DeepSeek V4.1 Flash, and Gemini 4 Hydrogen) were used to help draft code, Lean 4 proofs, and LaTeX; every Lean module is verified directly by the Lean 4.35.0-rc4 kernel (`lake build`, `axiom-audit` in CI, and `#print axioms`).
