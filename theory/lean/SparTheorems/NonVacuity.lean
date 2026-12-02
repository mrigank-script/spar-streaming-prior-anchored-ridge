import SparTheorems.Core
import SparTheorems.Ogd
import SparTheorems.Hedge
import SparTheorems.BoxD
import SparTheorems.Coupled

/-!
# Non-vacuity witnesses

Concrete instantiations demonstrating that the hypothesis sets of the main
theorems in `SparTheorems` are jointly satisfiable (ruling out vacuous truth).
-/

/-- Concrete witness for `pull_identity` and `eigenbasis_pull_identity`. -/
example : ∃ (μ ρ b g w : ℝ), μ ≠ 0 ∧ μ + ρ ≠ 0 ∧
    (b + ρ * g) / (μ + ρ) - w
      = (μ / (μ + ρ)) * (b / μ - w) + (ρ / (μ + ρ)) * (g - w) :=
  ⟨3, 1, 6, 1, 2, by norm_num, by norm_num, pull_identity 3 1 6 1 2 (by norm_num) (by norm_num)⟩

/-- Concrete witness for `optimal_pull_min` and `safety_threshold`. -/
example : ∃ (v c s : ℝ), 0 < v ∧ 0 ≤ c ∧ 0 ≤ s ∧
    s * (v + c) ≤ 2 * v ∧ (1 - s) ^ 2 * v + s ^ 2 * c ≤ v := by
  refine ⟨1, 3, 1 / 4, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
  exact (safety_threshold 1 3 (1 / 4) (by norm_num) (by norm_num) (by norm_num)).2 (by norm_num)

/-- Concrete witness for `refresh_contraction_rate`, `refresh_variance_lt`, and `refresh_variance_lb`. -/
example : ∃ (s ρ v : ℝ), 0 < s ∧ s < 1 ∧ 0 ≤ ρ ∧ ρ < 1 ∧ 0 < v ∧
    0 < s * (2 - s) ∧ s * (2 - s) < 1 ∧
    (1 - s) ^ 2 * v ≤
      v * (1 - 2 * s * (1 + s - s ^ 2) * (1 - ρ)
             / ((1 + s * (2 - s)) * (1 - s * (2 - s) * ρ))) ∧
    v * (1 - 2 * s * (1 + s - s ^ 2) * (1 - ρ)
           / ((1 + s * (2 - s)) * (1 - s * (2 - s) * ρ))) < v := by
  refine ⟨1 / 4, 1 / 2, 1, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
  have hcr := refresh_contraction_rate (1 / 4) (by norm_num) (by norm_num)
  have hlb := refresh_variance_lb (1 / 4) (1 / 2) 1
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hlt := refresh_variance_lt (1 / 4) (1 / 2) 1
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  exact ⟨hcr.1, hcr.2, hlb, hlt⟩

/-- Concrete witness for `debiased_dial_contraction`. -/
example : ∃ (β u0 ustar : ℝ) (u : ℕ → ℝ),
    0 < β ∧ β < 2 ∧ u 0 = u0 ∧ (∀ n, u (n + 1) = (1 - β) * u n + β * ustar) ∧
    |1 - β| < 1 ∧ |u 3 - ustar| = |1 - β| ^ 3 * |u0 - ustar| := by
  let u : ℕ → ℝ := fun n => 1 + (4 / 5 : ℝ) ^ n * (2 - 1)
  have hu0 : u 0 = 2 := by simp [u]
  have hrec : ∀ n, u (n + 1) = (1 - 1 / 5) * u n + (1 / 5) * 1 := by
    intro n
    dsimp [u]
    rw [pow_succ]
    ring
  have hc := debiased_dial_contraction (1 / 5) 2 1 (by norm_num) (by norm_num) 3 u hu0 hrec
  exact ⟨1 / 5, 2, 1, u, by norm_num, by norm_num, hu0, hrec, hc.1, hc.2⟩

/-- Concrete witness for `window_optimum` and `windowRisk_global_min`. -/
example : ∃ (c' ν2 wstar w : ℝ), 0 < c' ∧ 0 < ν2 ∧
    wstar ∈ Set.Ioo 0 2 ∧ w ∈ Set.Ioo 0 2 ∧ w ≠ wstar ∧
    c' * wstar ^ 3 = ν2 * (2 - wstar) ^ 2 ∧
    windowRisk c' ν2 wstar < windowRisk c' ν2 w := by
  refine ⟨1, 1, 1, 1 / 2, by norm_num, by norm_num, ⟨by norm_num, by norm_num⟩,
    ⟨by norm_num, by norm_num⟩, by norm_num, by norm_num, ?_⟩
  exact windowRisk_global_min 1 1 1 (1 / 2) (by norm_num) (by norm_num)
    ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩ (by norm_num) (by norm_num)

/-- Concrete witness for `ogd_regret_sq_loss_D_opt` (Proposition 8(i), full D-dim squared loss). -/
example : ∃ (z we ge : ℕ → (Fin 1 → ℝ)) (y : ℕ → ℝ) (w : ℕ → (Fin 1 → ℝ)) (ss : Fin 1 → ℝ),
    inBox (w 0) ∧ inBox ss ∧
    (∀ t, normSq (z t) ≤ (1 : ℝ) ^ 2) ∧
    (∀ t, normSq (we t) ≤ (1 : ℝ) ^ 2) ∧
    (∀ t, normSq (ge t) ≤ (1 : ℝ) ^ 2) ∧
    (∀ t, |y t| ≤ (0 : ℝ)) ∧
    (∑ t ∈ Finset.range 1, sqPredLoss (z t) (we t) (ge t) (y t) (w t))
      - (∑ t ∈ Finset.range 1, sqPredLoss (z t) (we t) (ge t) (y t) ss)
      ≤ (4 * 1 * 1 * (Real.sqrt 2 * 1 * 1 + 0)) * Real.sqrt (2 * (1 : ℝ) * (1 : ℝ)) := by
  let z : ℕ → (Fin 1 → ℝ) := fun _ _ => 1
  let we : ℕ → (Fin 1 → ℝ) := fun _ _ => 1
  let ge : ℕ → (Fin 1 → ℝ) := fun _ _ => 0
  let y : ℕ → ℝ := fun _ => 0
  let η : ℝ := Real.sqrt ((1 : ℕ) : ℝ) / ((4 * 1 * 1 * (Real.sqrt 2 * 1 * 1 + 0)) * Real.sqrt ((1 : ℕ) : ℝ))
  let w : ℕ → (Fin 1 → ℝ) := Nat.rec (fun _ => 1 / 2)
    (fun t wt => projBoxD (wt - fun i => η * sqPredGrad (z t) (we t) (ge t) (y t) wt i))
  let ss : Fin 1 → ℝ := fun _ => 0
  have hz : ∀ t, normSq (z t) ≤ (1 : ℝ) ^ 2 := fun _ => by simp [z, normSq]
  have hwe : ∀ t, normSq (we t) ≤ (1 : ℝ) ^ 2 := fun _ => by simp [we, normSq]
  have hge : ∀ t, normSq (ge t) ≤ (1 : ℝ) ^ 2 := fun _ => by simp [ge, normSq]
  have hy : ∀ t, |y t| ≤ (0 : ℝ) := fun _ => by simp [y]
  have hw0 : inBox (w 0) := fun _ => ⟨by dsimp [w]; norm_num, by dsimp [w]; norm_num⟩
  have hss : inBox ss := fun _ => ⟨by norm_num, by norm_num⟩
  have hrec : ∀ t, w (t + 1) = projBoxD (w t - fun i => η * sqPredGrad (z t) (we t) (ge t) (y t) (w t) i) :=
    fun _ => rfl
  refine ⟨z, we, ge, y, w, ss, hw0, hss, hz, hwe, hge, hy, ?_⟩
  simpa using ogd_regret_sq_loss_D_opt z we ge y w 1 1 0 ss
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) 1 (by norm_num)
    hz hwe hge hy hrec hw0 hss

/-- Concrete witness for `hedge_mixture_regret` (Proposition 8(ii)). -/
example : ∃ (pred : Fin 2 → ℕ → ℝ) (y : ℕ → ℝ) (η M : ℝ),
    0 < η ∧ η * M < 1 ∧ (∀ i t, predLoss pred y i t ≤ M) ∧
    (∑ t ∈ Finset.range 2, mixLoss pred y η t)
      ≤ (Lcum (predLoss pred y) 0 2 + Real.log (2 : ℝ) / η) / (1 - η * M) := by
  let pred : Fin 2 → ℕ → ℝ := fun i _ => if i = 0 then 0 else 1
  let y : ℕ → ℝ := fun _ => 0
  have hbnd : ∀ i t, predLoss pred y i t ≤ (1 : ℝ) := by
    intro i t
    fin_cases i <;> simp [predLoss, pred, y]
  refine ⟨pred, y, 1 / 2, 1, by norm_num, by norm_num, hbnd, ?_⟩
  exact hedge_mixture_regret pred y (1 / 2) 1 (by norm_num) hbnd (by norm_num) 2 0

/-- Concrete witness for `de_collapse` (Theorem 10 renormalization identity). -/
example : ∃ (ρ ζ θ : ℝ), 0 < 1 + ζ * θ ∧ ζ * θ ≠ 0 ∧
    ρ / (Real.log (1 + ζ * θ) / (ζ * θ))
      = ρ * (Real.exp (ζ * ((Real.log (1 + ζ * θ) / (ζ * θ)) * θ)) - 1)
          / (ζ * ((Real.log (1 + ζ * θ) / (ζ * θ)) * θ)) :=
  ⟨1 / 10, 1, 1, by norm_num, by norm_num, de_collapse (1 / 10) 1 1 (by norm_num) (by norm_num)⟩

/-- Concrete witness for `joint_rate_lt_one` and `joint_tracking` (Theorem 11(i)). -/
example : ∃ (β η a b ξ : ℝ) (ew eρ ξw ξρ : ℕ → ℝ),
    0 < β ∧ β ≤ 1 ∧ 0 < η ∧ η ≤ 1 ∧ 0 < a ∧ 0 < b ∧ a * b < β * η ∧
    joint_rate β η a b < 1 ∧
    (∀ m, ew (m + 1) ≤ (1 - β) * ew m + a * eρ m + ξw m) ∧
    (∀ m, eρ (m + 1) ≤ b * ew m + (1 - η) * eρ m + ξρ m) ∧
    (∀ m, 0 ≤ ew m) ∧
    (∀ m, max (ξw m) (joint_r β η a b * ξρ m) ≤ ξ) ∧ 0 ≤ ξ ∧
    max (ew 2) (joint_r β η a b * eρ 2)
      ≤ joint_rate β η a b ^ 2 * max (ew 0) (joint_r β η a b * eρ 0)
        + ξ / (1 - joint_rate β η a b) := by
  let ew : ℕ → ℝ := fun _ => 1
  let eρ : ℕ → ℝ := fun _ => 1
  let ξw : ℕ → ℝ := fun _ => 1 / 10
  let ξρ : ℕ → ℝ := fun _ => 1 / 20
  have hr_val : joint_r (1 / 5) (3 / 20) (1 / 10) (1 / 10) = 1 := by
    unfold joint_r
    norm_num
  refine ⟨1 / 5, 3 / 20, 1 / 10, 1 / 10, 1 / 10, ew, eρ, ξw, ξρ,
    by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    joint_rate_lt_one (1 / 5) (3 / 20) (1 / 10) (1 / 10)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    fun _ => by dsimp [ew, eρ, ξw]; norm_num,
    fun _ => by dsimp [ew, eρ, ξρ]; norm_num,
    fun _ => by dsimp [ew]; norm_num,
    fun _ => by rw [hr_val]; dsimp [ξw, ξρ]; norm_num,
    by norm_num, ?_⟩
  exact joint_tracking (1 / 5) (3 / 20) (1 / 10) (1 / 10) (1 / 10) ew eρ ξw ξρ
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun _ => by dsimp [ew, eρ, ξw]; norm_num)
    (fun _ => by dsimp [ew, eρ, ξρ]; norm_num)
    (fun _ => by dsimp [ew]; norm_num)
    (fun _ => by rw [hr_val]; dsimp [ξw, ξρ]; norm_num)
    (by norm_num) 2
