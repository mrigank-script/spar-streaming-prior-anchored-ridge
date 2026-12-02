import Mathlib

/-!
# OGD regret on the anchor pull + the window optimum

Machine-checked core of the composition-theorem chain (scalar-pull
family). No probabilistic assumptions anywhere.

## Table of contents

### Subgradient Identity
* `sq_subgradient`     : the EXACT subgradient identity for squared losses
  along the segment family (the loss-convexity step of the composition bound).

### Box Projection
* `projBox_dist_sq_le` : the box projection [0,1] is a contraction in
  squared distance toward any point of the box.

### OGD Regret (1-Dimensional)
* `ogd_regret_box`     : the Zinkevich step: OGD with projection to [0,1]
  has regret ≤ (w_0 - sstar)^2 / (2*eta) + eta*T*G^2/2 against any fixed
  sstar in the box, for any losses satisfying the subgradient inequality
  with gradient bound G.
* `ogd_regret_segment` : Proposition 8(i) assembled: squared error along the
  pull-identity segment family satisfies the subgradient identity exactly
  (gradient g_t = 2*b_t*(a_t + b_t*w_t)), hence OGD on the anchor pull
  is no-regret against any fixed pull.

### Window Optimum
* `window_optimum`     : the Window Sign minimizer is optimal via the EXACT
  factorization R(w) - R(wstar) = (nu^2 / (w^2 * wstar^3)) * (w - wstar)^2
  * (2w + wstar) >= 0.

### Window Convexity
* `window_second_deriv_pos` : positivity of `6ν²/w⁴ + 4c'/(2−w)³` on `(0, 2)`.
* `windowRisk`              : exact mean-field window risk `c'·w/(2−w) + ν²/w²`.
* `windowRisk_hasDerivAt`   : first derivative of `windowRisk` via `HasDerivAt`.
* `windowRisk_deriv_hasDerivAt` : second derivative of `windowRisk` via `HasDerivAt`.
* `windowRisk_strictConvexOn`   : strict convexity of `windowRisk` on `(0, 2)`.
* `windowRisk_global_min`       : unique global optimality at the FOC `c'·w*³ = ν²·(2−w*)²`.
-/

/-! ## Subgradient Identity
This section contains the exact subgradient identity for squared losses
along the segment family (the loss-convexity step of the composition
bound).
-/

theorem sq_subgradient (a b s t : ℝ) :
    (a + b * s) ^ 2 - (a + b * t) ^ 2 - 2 * b * (a + b * t) * (s - t)
      = (b * (s - t)) ^ 2 := by
  ring


/-! ## Box Projection
This section contains the projection onto the box [0,1] and the lemmas
showing it is a contraction in squared distance toward any point of the
box.
-/

/-- Projection onto the box [0,1]. -/
def projBox (x : ℝ) : ℝ := min 1 (max 0 x)

theorem projBox_le (x : ℝ) : projBox x ≤ 1 := min_le_left _ _

theorem projBox_nonneg (x : ℝ) : 0 ≤ projBox x :=
  le_min zero_le_one (le_max_left 0 x)

theorem projBox_of_le {x : ℝ} (hx : x ≤ 0) : projBox x = 0 := by
  unfold projBox
  rw [max_eq_left hx, min_eq_right zero_le_one]

theorem projBox_of_ge {x : ℝ} (hx : 1 ≤ x) : projBox x = 1 := by
  have h0x : (0:ℝ) ≤ x := le_trans zero_le_one hx
  unfold projBox
  rw [max_eq_right h0x, min_eq_left hx]

theorem projBox_self {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : projBox x = x := by
  unfold projBox
  rw [max_eq_right h0, min_eq_right h1]

/-- The box projection is a contraction in squared distance toward any
point of the box. -/
theorem projBox_dist_sq_le (s x : ℝ) (h1 : 0 ≤ s) (h2 : s ≤ 1) :
    (projBox x - s) ^ 2 ≤ (x - s) ^ 2 := by
  rcases le_total x 0 with hx0 | hx0
  · rw [projBox_of_le hx0]
    have key : (x - s) ^ 2 - s ^ 2 = x * (x - 2 * s) := by ring
    have hxs : x - 2 * s ≤ 0 := by linarith
    have hprod : 0 ≤ x * (x - 2 * s) := by nlinarith
    nlinarith [key, hprod, sq_nonneg s]
  · rcases le_total x 1 with hx1 | hx1
    · rw [projBox_self hx0 hx1]
    · rw [projBox_of_ge hx1]
      have key : (x - s) ^ 2 - (1 - s) ^ 2 = (x - 1) * (x + 1 - 2 * s) := by
        ring
      have hlo : 0 ≤ x - 1 := by linarith
      have hhi : 0 ≤ x + 1 - 2 * s := by linarith
      have hprod : 0 ≤ (x - 1) * (x + 1 - 2 * s) := mul_nonneg hlo hhi
      nlinarith [key, hprod, sq_nonneg (1 - s)]


/-! ## OGD Regret (1-Dimensional)
This section contains the Zinkevich step for OGD with projection to
[0,1], the telescoped regret bound on the box, and the assembled
composition bound for squared errors along the pull-identity segment
family.
-/

theorem ogd_step (l : ℕ → ℝ → ℝ) (g w : ℕ → ℝ) (η sstar : ℝ) (hη : 0 < η)
    (t : ℕ)
    (hconv : ∀ s, s ∈ Set.Icc (0:ℝ) 1 →
      l t (w t) + g t * (s - w t) ≤ l t s)
    (hrec : w (t + 1) = projBox (w t - η * g t))
    (hs : sstar ∈ Set.Icc (0:ℝ) 1) :
    l t (w t) - l t sstar
      ≤ ((w t - sstar) ^ 2 - (w (t + 1) - sstar) ^ 2) / (2 * η)
        + η * (g t) ^ 2 / 2 := by
  have hgrad : l t (w t) - l t sstar ≤ g t * (w t - sstar) := by
    have h := hconv sstar hs
    linarith
  have hclip : (w (t + 1) - sstar) ^ 2 ≤ (w t - η * g t - sstar) ^ 2 := by
    rw [hrec]
    exact projBox_dist_sq_le sstar _ hs.1 hs.2
  have hexp : (w t - η * g t - sstar) ^ 2
      = (w t - sstar) ^ 2 - 2 * η * g t * (w t - sstar) + (η * g t) ^ 2 := by
    ring
  rw [hexp] at hclip
  have h2η : (0:ℝ) < 2 * η := by linarith
  have hkey : g t * (w t - sstar)
      ≤ (((w t - sstar) ^ 2 - (w (t + 1) - sstar) ^ 2) + (η * g t) ^ 2)
        / (2 * η) := by
    rw [le_div_iff₀ h2η]
    have hlin : (g t * (w t - sstar)) * (2 * η)
        ≤ ((w t - sstar) ^ 2 - (w (t + 1) - sstar) ^ 2)
          + (η * g t) ^ 2 := by
      nlinarith [hclip]
    linarith
  have hsplit : (((w t - sstar) ^ 2 - (w (t + 1) - sstar) ^ 2)
      + (η * g t) ^ 2) / (2 * η)
      = ((w t - sstar) ^ 2 - (w (t + 1) - sstar) ^ 2) / (2 * η)
        + η * (g t) ^ 2 / 2 := by
    rw [add_div]
    have hq : (η * g t) ^ 2 / (2 * η) = η * (g t) ^ 2 / 2 := by
      field_simp
    rw [hq]
  rw [hsplit] at hkey
  linarith [hgrad, hkey]

/-- **Zinkevich on the box** (no probability anywhere). -/
theorem ogd_regret_box (l : ℕ → ℝ → ℝ) (g w : ℕ → ℝ) (η G sstar : ℝ)
    (hη : 0 < η) (T : ℕ)
    (hconv : ∀ t s, s ∈ Set.Icc (0:ℝ) 1 →
      l t (w t) + g t * (s - w t) ≤ l t s)
    (hbnd : ∀ t, |g t| ≤ G)
    (hrec : ∀ t, w (t + 1) = projBox (w t - η * g t))
    (hs : sstar ∈ Set.Icc (0:ℝ) 1) :
    (∑ t ∈ Finset.range T, l t (w t))
      - (∑ t ∈ Finset.range T, l t sstar)
      ≤ (w 0 - sstar) ^ 2 / (2 * η) + η * T * G ^ 2 / 2 := by
  have main : ∀ n : ℕ,
      ((∑ t ∈ Finset.range n, l t (w t))
        - (∑ t ∈ Finset.range n, l t sstar)
        + (w n - sstar) ^ 2 / (2 * η))
      ≤ (w 0 - sstar) ^ 2 / (2 * η)
        + ∑ t ∈ Finset.range n, η * (g t) ^ 2 / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have step := ogd_step l g w η sstar hη n
        (fun s hs' => hconv n s hs') (hrec n) hs
      rw [sub_div] at step
      have hs1 := Finset.sum_range_succ (fun t => l t (w t)) n
      have hs2 := Finset.sum_range_succ (fun t => l t sstar) n
      have hs3 := Finset.sum_range_succ (fun t => η * (g t) ^ 2 / 2) n
      rw [hs1, hs2, hs3]
      have rearr : ((∑ t ∈ Finset.range n, l t (w t) + l n (w n))
            - (∑ t ∈ Finset.range n, l t sstar + l n sstar))
           = ((∑ t ∈ Finset.range n, l t (w t))
             - (∑ t ∈ Finset.range n, l t sstar))
             + (l n (w n) - l n sstar) := by ring
      have combined : (((∑ t ∈ Finset.range n, l t (w t))
             - (∑ t ∈ Finset.range n, l t sstar)) + (l n (w n) - l n sstar)
             + (w (n + 1) - sstar) ^ 2 / (2 * η))
           ≤ ((w 0 - sstar) ^ 2 / (2 * η)
               + ∑ t ∈ Finset.range n, η * (g t) ^ 2 / 2)
             + η * (g n) ^ 2 / 2 := by
        have hadd := add_le_add ih step
        linarith [hadd, rearr]
      linarith [combined, rearr]
  have hmain := main T
  have h2ηnn : (0:ℝ) ≤ 2 * η := by linarith
  have hpot : 0 ≤ (w T - sstar) ^ 2 / (2 * η) :=
    div_nonneg (sq_nonneg _) h2ηnn
  have hheat : ∑ t ∈ Finset.range T, η * (g t) ^ 2 / 2
      ≤ η * T * G ^ 2 / 2 := by
    have hg2 : ∀ t ∈ Finset.range T, (g t) ^ 2 ≤ G ^ 2 := by
      intro t _
      obtain ⟨hlo, hhi⟩ := abs_le.mp (hbnd t)
      nlinarith [hlo, hhi, sq_nonneg G]
    have hle : ∀ t ∈ Finset.range T, η * (g t) ^ 2 / 2 ≤ η * G ^ 2 / 2 := by
      intro t ht
      exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (hg2 t ht)
        hη.le) (by norm_num)
    have hsumle : ∑ t ∈ Finset.range T, η * (g t) ^ 2 / 2
        ≤ ∑ _t ∈ Finset.range T, η * G ^ 2 / 2 :=
      Finset.sum_le_sum hle
    have hcard : ∑ _t ∈ Finset.range T, η * G ^ 2 / 2
        = η * T * G ^ 2 / 2 := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      push_cast
      ring
    linarith [hsumle, hcard]
  linarith [hmain, hpot, hheat]

/-- **The composition theorem (scalar-pull family), machine-checked.**
Losses are squared errors along the pull-identity segment
`a_t + b_t * s`; OGD on the pull s ∈ [0,1] has regret
`≤ 1/(2*eta) + eta*T*Gmax^2/2` against any fixed pull in the box. -/
theorem ogd_regret_segment (a b w : ℕ → ℝ) (η Gmax sstar : ℝ)
    (hη : 0 < η) (T : ℕ)
    (hbnd : ∀ t, |2 * b t * (a t + b t * w t)| ≤ Gmax)
    (hrec : ∀ t, w (t + 1)
      = projBox (w t - η * (2 * b t * (a t + b t * w t))))
    (hw0 : w 0 ∈ Set.Icc (0:ℝ) 1) (hs : sstar ∈ Set.Icc (0:ℝ) 1) :
    (∑ t ∈ Finset.range T, (a t + b t * w t) ^ 2)
      - (∑ t ∈ Finset.range T, (a t + b t * sstar) ^ 2)
      ≤ 1 / (2 * η) + η * T * Gmax ^ 2 / 2 := by
  have hconv : ∀ t s, s ∈ Set.Icc (0:ℝ) 1 →
      (a t + b t * w t) ^ 2
        + (2 * b t * (a t + b t * w t)) * (s - w t)
      ≤ (a t + b t * s) ^ 2 := by
    intro t s _
    have idt := sq_subgradient (a t) (b t) s (w t)
    have hnn : 0 ≤ (b t * (s - w t)) ^ 2 := sq_nonneg _
    linarith
  have hreg := ogd_regret_box
    (fun t s => (a t + b t * s) ^ 2)
    (fun t => 2 * b t * (a t + b t * w t)) w η Gmax sstar hη T
    hconv (fun t => hbnd t) (fun t => hrec t) hs
  have hw0s : (w 0 - sstar) ^ 2 ≤ 1 := by
    have h1 := hw0.1
    have h2 := hw0.2
    have h3 := hs.1
    have h4 := hs.2
    have hup : 0 ≤ 1 - (w 0 - sstar) := by linarith
    have hdown : 0 ≤ 1 + (w 0 - sstar) := by linarith
    have hprod : 0 ≤ (1 - (w 0 - sstar)) * (1 + (w 0 - sstar)) :=
      mul_nonneg hup hdown
    have hkey : (1 - (w 0 - sstar)) * (1 + (w 0 - sstar))
        = 1 - (w 0 - sstar) ^ 2 := by ring
    nlinarith [hprod, hkey]
  have h2ηpos : (0:ℝ) < 2 * η := by linarith
  have hbound : (w 0 - sstar) ^ 2 / (2 * η) ≤ 1 / (2 * η) := by
    have hkey : (w 0 - sstar) ^ 2 / (2 * η) - 1 / (2 * η)
        = ((w 0 - sstar) ^ 2 - 1) / (2 * η) := by
      field_simp
    have hnum : (w 0 - sstar) ^ 2 - 1 ≤ 0 := by linarith
    have hdiv : ((w 0 - sstar) ^ 2 - 1) / (2 * η) ≤ 0 := by
      exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    linarith [hkey, hnum, hdiv]
  have hreg2 : (∑ t ∈ Finset.range T, (a t + b t * w t) ^ 2)
      - (∑ t ∈ Finset.range T, (a t + b t * sstar) ^ 2)
      ≤ (w 0 - sstar) ^ 2 / (2 * η) + η * T * Gmax ^ 2 / 2 := by
    simpa using hreg
  linarith [hreg2, hbound]


/-! ## Window Optimum
This section contains the optimality of the Window Sign minimizer via an
exact factorization of the risk difference into nonnegative factors.
-/

/-- The Window Sign minimizer is optimal via the EXACT factorization:
`R(w) - R(wstar) = (nu^2 / (w^2 * wstar^3)) * (w - wstar)^2 * (2w + wstar)`. -/
theorem window_optimum (c ν w wstar : ℝ) (hc : 0 < c) (hν : 0 < ν)
    (hw : 0 < w) (hwstar : 0 < wstar)
    (hcrit : wstar ^ 3 = 2 * ν ^ 2 / c) :
    c * wstar + ν ^ 2 / wstar ^ 2 ≤ c * w + ν ^ 2 / w ^ 2 := by
  have hc2 : c = 2 * ν ^ 2 / wstar ^ 3 := by
    rw [hcrit]
    field_simp
  have hfac : c * w + ν ^ 2 / w ^ 2 - (c * wstar + ν ^ 2 / wstar ^ 2)
      = (ν ^ 2 / (w ^ 2 * wstar ^ 3)) * (w - wstar) ^ 2 * (2 * w + wstar) := by
    rw [hc2]
    field_simp
    ring
  have hprod : 0 ≤ (ν ^ 2 / (w ^ 2 * wstar ^ 3)) * (w - wstar) ^ 2
      * (2 * w + wstar) := by positivity
  linarith [hfac, hprod]


/-! ## Window Convexity
This section contains the strict convexity of the exact window risk on
the interval (0, 2): its second derivative is strictly positive, so the
minimizer is unique.
-/

/-- **Second-derivative positivity of the exact window risk**: on the
interval `w ∈ (0,2)` with `c' > 0` and `ν² > 0`, the second derivative of
`R(w) = c'·w/(2−w) + ν²/w²` is `6ν²/w⁴ + 4c'/(2−w)³ > 0` (the
differentiation step is the inline calculus of the paper text), so `R` is
strictly convex and its minimizer is unique. -/
theorem window_second_deriv_pos (c' ν2 w : ℝ) (hc : 0 < c') (hν : 0 < ν2)
    (hw1 : 0 < w) (hw2 : w < 2) :
    0 < 6 * ν2 / w ^ 4 + 4 * c' / (2 - w) ^ 3 := by
  positivity

/-- Exact mean-field window risk `R(w) = c' * w / (2 - w) + ν2 / w²`. -/
noncomputable def windowRisk (c' ν2 w : ℝ) : ℝ :=
  c' * w / (2 - w) + ν2 / w ^ 2

/-- First derivative of `windowRisk` on `(0, 2)`:
`R'(w) = 2 c' / (2 - w)² - 2 ν2 / w³`. -/
theorem windowRisk_hasDerivAt (c' ν2 w : ℝ) (hw0 : w ≠ 0) (hw2 : 2 - w ≠ 0) :
    HasDerivAt (windowRisk c' ν2) (2 * c' / (2 - w) ^ 2 - 2 * ν2 / w ^ 3) w := by
  have h1 : HasDerivAt (fun x : ℝ => c' * x) (0 * w + c' * 1) w :=
    (hasDerivAt_const w c').fun_mul (hasDerivAt_id w)
  have h2 : HasDerivAt (fun x : ℝ => 2 - x) (0 - 1) w :=
    (hasDerivAt_const w (2 : ℝ)).fun_sub (hasDerivAt_id w)
  have hq1 : HasDerivAt (fun x : ℝ => c' * x / (2 - x))
      (((0 * w + c' * 1) * (2 - w) - (c' * w) * (0 - 1)) / (2 - w) ^ 2) w :=
    h1.fun_div h2 hw2
  have hq1' : (((0 * w + c' * 1) * (2 - w) - (c' * w) * (0 - 1)) / (2 - w) ^ 2)
      = 2 * c' / (2 - w) ^ 2 := by
    field_simp
    ring
  rw [hq1'] at hq1
  have h3 : HasDerivAt (fun _ : ℝ => ν2) 0 w := hasDerivAt_const w ν2
  have h4 : HasDerivAt (fun x : ℝ => x ^ 2) ((2 : ℕ) * w ^ (2 - 1) * 1) w :=
    (hasDerivAt_id w).fun_pow 2
  have hw2_ne : w ^ 2 ≠ 0 := pow_ne_zero 2 hw0
  have hq2 : HasDerivAt (fun x : ℝ => ν2 / x ^ 2)
      ((0 * w ^ 2 - ν2 * ((2 : ℕ) * w ^ (2 - 1) * 1)) / (w ^ 2) ^ 2) w :=
    h3.fun_div h4 hw2_ne
  have hq2' : (0 * w ^ 2 - ν2 * ((2 : ℕ) * w ^ (2 - 1) * 1)) / (w ^ 2) ^ 2
      = -(2 * ν2 / w ^ 3) := by
    norm_num
    field_simp
  rw [hq2'] at hq2
  have hadd := hq1.fun_add hq2
  have hval : 2 * c' / (2 - w) ^ 2 + -(2 * ν2 / w ^ 3)
      = 2 * c' / (2 - w) ^ 2 - 2 * ν2 / w ^ 3 := by ring
  rw [hval] at hadd
  exact hadd

/-- Second derivative of `windowRisk` on `(0, 2)`:
`R''(w) = 6 ν2 / w⁴ + 4 c' / (2 - w)³`. -/
theorem windowRisk_deriv_hasDerivAt (c' ν2 w : ℝ) (hw0 : w ≠ 0) (hw2 : 2 - w ≠ 0) :
    HasDerivAt (fun x => 2 * c' / (2 - x) ^ 2 - 2 * ν2 / x ^ 3)
      (6 * ν2 / w ^ 4 + 4 * c' / (2 - w) ^ 3) w := by
  have h1 : HasDerivAt (fun _ : ℝ => 2 * c') 0 w := hasDerivAt_const w (2 * c')
  have h2_inner : HasDerivAt (fun x : ℝ => 2 - x) (0 - 1) w :=
    (hasDerivAt_const w (2 : ℝ)).fun_sub (hasDerivAt_id w)
  have h2 : HasDerivAt (fun x : ℝ => (2 - x) ^ 2)
      ((2 : ℕ) * (2 - w) ^ (2 - 1) * (0 - 1)) w :=
    h2_inner.fun_pow 2
  have h2_ne : (2 - w) ^ 2 ≠ 0 := pow_ne_zero 2 hw2
  have hq1 : HasDerivAt (fun x : ℝ => 2 * c' / (2 - x) ^ 2)
      ((0 * (2 - w) ^ 2 - (2 * c') * ((2 : ℕ) * (2 - w) ^ (2 - 1) * (0 - 1)))
        / ((2 - w) ^ 2) ^ 2) w :=
    h1.fun_div h2 h2_ne
  have hq1' : (0 * (2 - w) ^ 2 - (2 * c') * ((2 : ℕ) * (2 - w) ^ (2 - 1) * (0 - 1)))
      / ((2 - w) ^ 2) ^ 2 = 4 * c' / (2 - w) ^ 3 := by
    norm_num
    field_simp
    ring
  rw [hq1'] at hq1
  have h3 : HasDerivAt (fun _ : ℝ => 2 * ν2) 0 w := hasDerivAt_const w (2 * ν2)
  have h4 : HasDerivAt (fun x : ℝ => x ^ 3) ((3 : ℕ) * w ^ (3 - 1) * 1) w :=
    (hasDerivAt_id w).fun_pow 3
  have h4_ne : w ^ 3 ≠ 0 := pow_ne_zero 3 hw0
  have hq2 : HasDerivAt (fun x : ℝ => 2 * ν2 / x ^ 3)
      ((0 * w ^ 3 - (2 * ν2) * ((3 : ℕ) * w ^ (3 - 1) * 1)) / (w ^ 3) ^ 2) w :=
    h3.fun_div h4 h4_ne
  have hq2' : (0 * w ^ 3 - (2 * ν2) * ((3 : ℕ) * w ^ (3 - 1) * 1)) / (w ^ 3) ^ 2
      = -(6 * ν2 / w ^ 4) := by
    norm_num
    field_simp
    try ring
  rw [hq2'] at hq2
  have hsub := hq1.fun_sub hq2
  have hval : 4 * c' / (2 - w) ^ 3 - -(6 * ν2 / w ^ 4)
      = 6 * ν2 / w ^ 4 + 4 * c' / (2 - w) ^ 3 := by ring
  rwa [hval] at hsub

/-- **Strict convexity of the exact window risk on `(0, 2)`**: proved by
differentiating `windowRisk` twice via `HasDerivAt` and applying `strictConvexOn_of_deriv2_pos`. -/
theorem windowRisk_strictConvexOn (c' ν2 : ℝ) (hc : 0 < c') (hν : 0 < ν2) :
    StrictConvexOn ℝ (Set.Ioo 0 2) (windowRisk c' ν2) := by
  apply strictConvexOn_of_deriv2_pos (convex_Ioo 0 2)
  · exact fun x hx => (windowRisk_hasDerivAt c' ν2 x (ne_of_gt hx.1)
      (by linarith [hx.2])).continuousAt.continuousWithinAt
  · intro x hx
    have hx' : x ∈ Set.Ioo (0 : ℝ) 2 := interior_subset hx
    have hev : deriv (windowRisk c' ν2)
        =ᶠ[nhds x] fun y => 2 * c' / (2 - y) ^ 2 - 2 * ν2 / y ^ 3 := by
      filter_upwards [isOpen_Ioo.mem_nhds hx'] with y hy
      exact (windowRisk_hasDerivAt c' ν2 y (ne_of_gt hy.1) (by linarith [hy.2])).deriv
    have hd2 : deriv (deriv (windowRisk c' ν2)) x = 6 * ν2 / x ^ 4 + 4 * c' / (2 - x) ^ 3 := by
      rw [hev.deriv_eq]
      exact (windowRisk_deriv_hasDerivAt c' ν2 x (ne_of_gt hx'.1) (by linarith [hx'.2])).deriv
    change 0 < deriv (deriv (windowRisk c' ν2)) x
    rw [hd2]
    exact window_second_deriv_pos c' ν2 x hc hν hx'.1 hx'.2

/-- **Unique global optimality of the exact window risk on `(0, 2)`**: any
`wstar ∈ (0, 2)` satisfying the first-order condition `c' * wstar³ = ν2 * (2 - wstar)²`
strictly minimizes `windowRisk c' ν2` over `(0, 2)`. -/
theorem windowRisk_global_min (c' ν2 wstar w : ℝ) (hc : 0 < c') (hν : 0 < ν2)
    (hwstar : wstar ∈ Set.Ioo 0 2) (hw : w ∈ Set.Ioo 0 2) (hne : w ≠ wstar)
    (hfoc : c' * wstar ^ 3 = ν2 * (2 - wstar) ^ 2) :
    windowRisk c' ν2 wstar < windowRisk c' ν2 w := by
  set f := windowRisk c' ν2
  set f' := fun x : ℝ => 2 * c' / (2 - x) ^ 2 - 2 * ν2 / x ^ 3
  have hfoc0 : f' wstar = 0 := by
    dsimp [f']
    have h1 : wstar ≠ 0 := ne_of_gt hwstar.1
    have h2 : 2 - wstar ≠ 0 := by linarith [hwstar.2]
    field_simp
    nlinarith [hfoc]
  have hmono : StrictMonoOn f' (Set.Ioo 0 2) := by
    apply strictMonoOn_of_hasDerivWithinAt_pos (convex_Ioo 0 2)
    · exact fun x hx => (windowRisk_deriv_hasDerivAt c' ν2 x (ne_of_gt hx.1)
        (by linarith [hx.2])).continuousAt.continuousWithinAt
    · intro x hx
      have hx' := interior_subset hx
      exact (windowRisk_deriv_hasDerivAt c' ν2 x (ne_of_gt hx'.1)
        (by linarith [hx'.2])).hasDerivWithinAt
    · intro x hx
      have hx' := interior_subset hx
      exact window_second_deriv_pos c' ν2 x hc hν hx'.1 hx'.2
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hmvt : ∃ c ∈ Set.Ioo w wstar, f' c = (f wstar - f w) / (wstar - w) := by
      apply exists_hasDerivAt_eq_slope f f' hlt
      · exact fun x hx => (windowRisk_hasDerivAt c' ν2 x (ne_of_gt (lt_of_lt_of_le hw.1 hx.1))
          (by linarith [hx.2, hwstar.2])).continuousAt.continuousWithinAt
      · exact fun x hx => windowRisk_hasDerivAt c' ν2 x (ne_of_gt (lt_trans hw.1 hx.1))
          (by linarith [hx.2, hwstar.2])
    obtain ⟨c, hcI, hslope⟩ := hmvt
    have hc_in : c ∈ Set.Ioo 0 2 := ⟨lt_trans hw.1 hcI.1, lt_trans hcI.2 hwstar.2⟩
    have hfc_lt : f' c < 0 := by
      rw [← hfoc0]
      exact hmono hc_in hwstar hcI.2
    have hnum : f wstar - f w < 0 := by
      have hpos : 0 < wstar - w := sub_pos.mpr hlt
      rw [hslope, div_lt_iff₀ hpos, zero_mul] at hfc_lt
      exact hfc_lt
    linarith
  · have hmvt : ∃ c ∈ Set.Ioo wstar w, f' c = (f w - f wstar) / (w - wstar) := by
      apply exists_hasDerivAt_eq_slope f f' hgt
      · exact fun x hx => (windowRisk_hasDerivAt c' ν2 x (ne_of_gt (lt_of_lt_of_le hwstar.1 hx.1))
          (by linarith [hx.2, hw.2])).continuousAt.continuousWithinAt
      · exact fun x hx => windowRisk_hasDerivAt c' ν2 x (ne_of_gt (lt_trans hwstar.1 hx.1))
          (by linarith [hx.2, hw.2])
    obtain ⟨c, hcI, hslope⟩ := hmvt
    have hc_in : c ∈ Set.Ioo 0 2 := ⟨lt_trans hwstar.1 hcI.1, lt_trans hcI.2 hw.2⟩
    have hfc_pos : 0 < f' c := by
      rw [← hfoc0]
      exact hmono hwstar hc_in hcI.1
    have hnum : 0 < f w - f wstar := by
      have hpos : 0 < w - wstar := sub_pos.mpr hgt
      rw [hslope, lt_div_iff₀ hpos, zero_mul] at hfc_pos
      exact hfc_pos
    linarith
