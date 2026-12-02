import SparTheorems.Ogd
import SparTheorems.Hedge

/-!
# D-dimensional box extension

The key geometric fact: the coordinatewise box projection on (Fin D → ℝ)
is a contraction in squared ℓ₂ distance toward any point of the box,
because it is the sum of per-coordinate 1-dim contractions
(`projBox_dist_sq_le`). The OGD analysis then carries through with the
norm as a sum of squares, by the same argument as the 1-dim case.

## Table of contents

### Geometric Primitives
* `projBoxD`            : coordinatewise box projection.
* `normSq`              : squared ℓ₂ norm as a sum of squares.
* `dot`                 : Euclidean inner product.
* `inBox`               : box membership predicate.

### Box Projection
* `projBoxD_dist_sq_le` : the D-dim contraction (coordinatewise sum).

### Norm Expansion
* `sum_expand_sq`       : the norm expansion (the algebra step).

### OGD Step
* `ogd_step_D`          : the D-dimensional OGD step lemma.

### Regret Theorem
* `ogd_regret_box_D`    : Zinkevich on the D-dimensional box.

### Squared Prediction Loss Instantiation (Proposition 8(i))
* `sqPredLoss_subgradient` : exact convexity of D-dim squared prediction loss.
* `normSq_sqPredGrad_le`   : gradient norm bound G_B = 4 X W_max (√2 X W_max + Y).
* `ogd_regret_sq_loss_D`   : Proposition 8(i) regret bound for arbitrary η > 0.
* `ogd_regret_sq_loss_D_opt` : step-size specialization yielding G_B √(D T) ≤ G_B √(2 D T).
-/

/-! ## Geometric Primitives
This section contains the D-dimensional geometric definitions: the
coordinatewise box projection, the squared ℓ₂ norm, the Euclidean inner
product, and the box membership predicate.
-/

def projBoxD {D : ℕ} (x : Fin D → ℝ) : Fin D → ℝ :=
  fun i => projBox (x i)

def normSq {D : ℕ} (f : Fin D → ℝ) : ℝ :=
  ∑ i, (f i) ^ 2

def dot {D : ℕ} (f g : Fin D → ℝ) : ℝ :=
  ∑ i, f i * g i

def inBox {D : ℕ} (s : Fin D → ℝ) : Prop :=
  ∀ i, s i ∈ Set.Icc (0:ℝ) 1


/-! ## Box Projection
This section contains the projection lemmas: the coordinatewise
projection is a contraction in squared ℓ₂ distance toward any point of
the box, being the sum of per-coordinate 1-dim contractions.
-/

theorem projBoxD_le {D : ℕ} (x : Fin D → ℝ) (i : Fin D) :
    projBoxD x i ≤ 1 := projBox_le (x i)

theorem projBoxD_nonneg {D : ℕ} (x : Fin D → ℝ) (i : Fin D) :
    0 ≤ projBoxD x i := projBox_nonneg (x i)

/-- **D-dimensional box contraction**: the coordinatewise
projection is a contraction in squared ℓ₂ distance toward any point
of the box. This is the sum of per-coordinate 1-dim contractions. -/
theorem projBoxD_dist_sq_le {D : ℕ} (s x : Fin D → ℝ)
    (h1 : ∀ i, 0 ≤ s i) (h2 : ∀ i, s i ≤ 1) :
    normSq (projBoxD x - s) ≤ normSq (x - s) := by
  unfold normSq projBoxD
  simp only [Pi.sub_apply]
  exact Finset.sum_le_sum (fun i _ =>
    projBox_dist_sq_le (s i) (x i) (h1 i) (h2 i))


/-! ## Norm Expansion
This section contains the norm expansion identity — the algebra step that
expands the squared norm of the OGD update direction.
-/

/-- **Norm expansion** (the algebra step): expanding the squared norm of
(a - η·b - c). The per-coordinate identity is `ring`; the sum-level step
distributes the finite sum and factors the constants. -/
theorem sum_expand_sq {D : ℕ} (a b c : Fin D → ℝ) (η : ℝ) :
    normSq (a - (fun i => η * b i) - c)
      = normSq (a - c) - 2 * η * dot b (a - c) + η ^ 2 * normSq b := by
  unfold normSq dot
  simp only [Pi.sub_apply]
  have hper : ∀ i : Fin D,
      (a i - η * b i - c i) ^ 2
        = (a i - c i) ^ 2 + (-(2 * η * (b i * (a i - c i))))
            + η ^ 2 * (b i) ^ 2 := by
    intro i; ring
  rw [Finset.sum_congr rfl (fun i _ => hper i)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
      Finset.sum_neg_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  ring


/-! ## OGD Step
This section contains the D-dimensional OGD step lemma: with coordinatewise
clipping, the instantaneous regret is bounded by the potential decrease
plus `η ||g_t||² / 2`.
-/

/-- **D-dimensional OGD step lemma**: with coordinatewise clipping,
the instantaneous regret is bounded by the potential decrease plus
`η ||g_t||² / 2`. -/
theorem ogd_step_D {D : ℕ}
    (l : ℕ → (Fin D → ℝ) → ℝ) (g : ℕ → (Fin D → ℝ))
    (w : ℕ → (Fin D → ℝ)) (η : ℝ) (ss : Fin D → ℝ)
    (hη : 0 < η) (t : ℕ)
    (hconv : ∀ v, inBox v →
      l t (w t) + dot (g t) (v - w t) ≤ l t v)
    (hrec : w (t + 1) = projBoxD (w t - fun i => η * g t i))
    (hs : inBox ss) :
    l t (w t) - l t ss
      ≤ (normSq (w t - ss) - normSq (w (t + 1) - ss)) / (2 * η)
        + η * normSq (g t) / 2 := by
  have hgrad : l t (w t) - l t ss ≤ dot (g t) (w t - ss) := by
    have h := hconv ss hs
    have hneg : dot (g t) (ss - w t) + dot (g t) (w t - ss) = 0 := by
      unfold dot
      simp only [Pi.sub_apply]
      have hper : ∀ i : Fin D,
          g t i * (ss i - w t i) + g t i * (w t i - ss i) = 0 := by
        intro i; ring
      have hsum : ∑ i : Fin D,
          (g t i * (ss i - w t i) + g t i * (w t i - ss i)) = 0 := by
        rw [Finset.sum_congr rfl (fun i _ => hper i)]
        simp
      rw [← Finset.sum_add_distrib]
      exact hsum
    linarith
  have hclip : normSq (w (t + 1) - ss)
      ≤ normSq (w t - (fun i => η * g t i) - ss) := by
    rw [hrec]
    exact projBoxD_dist_sq_le ss _ (fun i => (hs i).1) (fun i => (hs i).2)
  have hnorm := sum_expand_sq (w t) (g t) ss η
  rw [hnorm] at hclip
  have h2η : (0:ℝ) < 2 * η := by linarith
  have hkey : dot (g t) (w t - ss)
      ≤ (normSq (w t - ss) - normSq (w (t + 1) - ss)
          + η ^ 2 * normSq (g t)) / (2 * η) := by
    rw [le_div_iff₀ h2η]
    nlinarith [hclip]
  have hsplit : (normSq (w t - ss) - normSq (w (t + 1) - ss)
      + η ^ 2 * normSq (g t)) / (2 * η)
      = (normSq (w t - ss) - normSq (w (t + 1) - ss)) / (2 * η)
        + η * normSq (g t) / 2 := by
    rw [add_div]
    have hq : η ^ 2 * normSq (g t) / (2 * η) = η * normSq (g t) / 2 := by
      field_simp
    rw [hq]
  rw [hsplit] at hkey
  linarith [hgrad, hkey]


/-! ## Regret Theorem
This section contains Zinkevich on the D-dimensional box: the telescoped
regret bound with the norm replacing the squared modulus.
-/

/-- **Zinkevich on the D-dimensional box** (no probability anywhere).
For arbitrary losses satisfying the subgradient inequality with
gradient norm bound, OGD with coordinatewise clipping has regret
≤ normSq(w_0 - s*)/(2η) + η·T·G²/2 against any fixed s* in the box.
The proof mirrors the 1-dim `ogd_regret_box` with `normSq` replacing
the squared norm and `dot` replacing the product. -/
theorem ogd_regret_box_D {D : ℕ}
    (l : ℕ → (Fin D → ℝ) → ℝ) (g : ℕ → (Fin D → ℝ))
    (w : ℕ → (Fin D → ℝ)) (η G : ℝ) (ss : Fin D → ℝ)
    (hη : 0 < η) (T : ℕ)
    (hconv : ∀ t v, inBox v →
      l t (w t) + dot (g t) (v - w t) ≤ l t v)
    (hbnd : ∀ t, normSq (g t) ≤ G ^ 2)
    (hrec : ∀ t, w (t + 1) = projBoxD (w t - fun i => η * g t i))
    (hs : inBox ss) :
    (∑ t ∈ Finset.range T, l t (w t)) - (∑ t ∈ Finset.range T, l t ss)
      ≤ normSq (w 0 - ss) / (2 * η) + η * T * G ^ 2 / 2 := by
  have main : ∀ n : ℕ,
      ((∑ t ∈ Finset.range n, l t (w t))
        - (∑ t ∈ Finset.range n, l t ss)
        + normSq (w n - ss) / (2 * η))
      ≤ normSq (w 0 - ss) / (2 * η)
        + ∑ t ∈ Finset.range n, η * normSq (g t) / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have step := ogd_step_D l g w η ss hη n
        (fun v hv => hconv n v hv) (hrec n) hs
      rw [sub_div] at step
      have hs1 := Finset.sum_range_succ (fun t => l t (w t)) n
      have hs2 := Finset.sum_range_succ (fun t => l t ss) n
      have hs3 := Finset.sum_range_succ (fun t => η * normSq (g t) / 2) n
      rw [hs1, hs2, hs3]
      have rearr : ((∑ t ∈ Finset.range n, l t (w t) + l n (w n))
            - (∑ t ∈ Finset.range n, l t ss + l n ss))
           = ((∑ t ∈ Finset.range n, l t (w t))
             - (∑ t ∈ Finset.range n, l t ss))
             + (l n (w n) - l n ss) := by ring
      have combined : (((∑ t ∈ Finset.range n, l t (w t))
             - (∑ t ∈ Finset.range n, l t ss)) + (l n (w n) - l n ss)
             + normSq (w (n + 1) - ss) / (2 * η))
           ≤ ((normSq (w 0 - ss) / (2 * η)
               + ∑ t ∈ Finset.range n, η * normSq (g t) / 2)
             + η * normSq (g n) / 2) := by
        have hadd := add_le_add ih step
        linarith [hadd, rearr]
      linarith [combined, rearr]
  have hmain := main T
  have h2ηnn : (0:ℝ) ≤ 2 * η := by linarith
  have hpot : 0 ≤ normSq (w T - ss) / (2 * η) := by
    unfold normSq
    exact div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) h2ηnn
  have hheat : ∑ t ∈ Finset.range T, η * normSq (g t) / 2
      ≤ η * T * G ^ 2 / 2 := by
    have hle : ∀ t ∈ Finset.range T, η * normSq (g t) / 2 ≤ η * G ^ 2 / 2 := by
      intro t _
      have hg' := hbnd t
      have hmul : η * normSq (g t) ≤ η * G ^ 2 :=
        mul_le_mul_of_nonneg_left hg' (le_of_lt hη)
      have hkey : η * normSq (g t) / 2 - η * G ^ 2 / 2
          = (η * normSq (g t) - η * G ^ 2) / 2 := by
        field_simp
      have h2pos : (0:ℝ) < 2 := by norm_num
      have hdiv : (η * normSq (g t) - η * G ^ 2) / 2 ≤ 0 := by
        apply div_nonpos_of_nonpos_of_nonneg
        · linarith
        · linarith
      linarith [hkey, hmul, hdiv]
    have hsumle : ∑ t ∈ Finset.range T, η * normSq (g t) / 2
        ≤ ∑ _t ∈ Finset.range T, η * G ^ 2 / 2 :=
      Finset.sum_le_sum hle
    have hcard : ∑ _t ∈ Finset.range T, η * G ^ 2 / 2
        = η * T * G ^ 2 / 2 := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      push_cast
      ring
    linarith [hsumle, hcard]
  linarith [hmain, hpot, hheat]


/-! ## Squared Prediction Loss Instantiation (Proposition 8(i))
This section instantiates `ogd_regret_box_D` for the D-dimensional squared
prediction loss along the pull-identity interpolation `(1-s) ⊙ we + s ⊙ ge`
in the instantaneous eigenbasis, proving convexity, the exact gradient norm
bound `G_B = 4 * X * W_max * (√2 * X * W_max + Y)`, the box diameter bound
`normSq (w_0 - s*) ≤ D`, and the tuned regret bound `G_B * √(D * T) ≤ G_B * √(2 * D * T)`.
-/

/-- Prediction residual `zᵀ((1 - s) ⊙ we + s ⊙ ge) - y` at pull profile `s`. -/
def predResidual {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ) (s : Fin D → ℝ) : ℝ :=
  dot z (fun i => (1 - s i) * we i + s i * ge i) - y

/-- Squared prediction loss `(predResidual z we ge y s)²`. -/
def sqPredLoss {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ) (s : Fin D → ℝ) : ℝ :=
  (predResidual z we ge y s) ^ 2

/-- Feature-weighted anchor-data difference vector `z_i (ge_i - we_i)`. -/
def diffVec {D : ℕ} (z we ge : Fin D → ℝ) : Fin D → ℝ :=
  fun i => z i * (ge i - we i)

/-- Gradient `∇_s sqPredLoss = 2 * predResidual * diffVec`. -/
def sqPredGrad {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ) (s : Fin D → ℝ) : Fin D → ℝ :=
  fun i => 2 * predResidual z we ge y s * diffVec z we ge i

theorem predResidual_sub {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ) (v w : Fin D → ℝ) :
    predResidual z we ge y v - predResidual z we ge y w
      = dot (diffVec z we ge) (v - w) := by
  unfold predResidual dot diffVec
  simp only [Pi.sub_apply]
  rw [sub_sub_sub_cancel_right, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

/-- **Exact convexity of the D-dimensional squared prediction loss**. -/
theorem sqPredLoss_subgradient {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ)
    (v w : Fin D → ℝ) :
    sqPredLoss z we ge y w + dot (sqPredGrad z we ge y w) (v - w)
      ≤ sqPredLoss z we ge y v := by
  set a : ℝ := predResidual z we ge y w
  set d : ℝ := dot (diffVec z we ge) (v - w)
  have hdiff : predResidual z we ge y v = a + d := by
    have h := predResidual_sub z we ge y v w
    linarith
  have hdot : dot (sqPredGrad z we ge y w) (v - w) = 2 * a * d := by
    unfold dot sqPredGrad
    simp only [Pi.sub_apply]
    have hpt : ∀ i : Fin D,
        2 * a * diffVec z we ge i * (v i - w i)
          = (2 * a) * (diffVec z we ge i * (v i - w i)) := by
      intro i; ring
    rw [Finset.sum_congr rfl (fun i _ => hpt i), ← Finset.mul_sum]
    rfl
  have hid : sqPredLoss z we ge y v - sqPredLoss z we ge y w
      - dot (sqPredGrad z we ge y w) (v - w) = d ^ 2 := by
    unfold sqPredLoss
    rw [hdiff, hdot]
    ring
  have hnn : 0 ≤ d ^ 2 := sq_nonneg d
  linarith

theorem dot_sq_le_normSq {D : ℕ} (f g : Fin D → ℝ) :
    (dot f g) ^ 2 ≤ normSq f * normSq g := by
  unfold dot normSq
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ f g

theorem normSq_convex_combo_le {D : ℕ} (s we ge : Fin D → ℝ) (hs : inBox s) :
    normSq (fun i => (1 - s i) * we i + s i * ge i) ≤ normSq we + normSq ge := by
  unfold normSq
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun i _ => ?_)
  have hi := hs i
  have hconv := convex_interp_sq_le (s i) (we i) (ge i) hi.1 hi.2
  have h1s : 0 ≤ 1 - s i := sub_nonneg.2 hi.2
  have hle1 : (1 - s i) * (we i) ^ 2 ≤ (we i) ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) (by linarith [hi.1])
  have hle2 : s i * (ge i) ^ 2 ≤ (ge i) ^ 2 :=
    mul_le_of_le_one_left (sq_nonneg _) hi.2
  linarith

theorem abs_predResidual_le {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ)
    (s : Fin D → ℝ) (X Wmax Y : ℝ)
    (hX : 0 ≤ X) (hW : 0 ≤ Wmax) (hs : inBox s)
    (hz : normSq z ≤ X ^ 2) (hwe : normSq we ≤ Wmax ^ 2)
    (hge : normSq ge ≤ Wmax ^ 2) (hy : |y| ≤ Y) :
    |predResidual z we ge y s| ≤ Real.sqrt 2 * X * Wmax + Y := by
  set u : Fin D → ℝ := fun i => (1 - s i) * we i + s i * ge i
  have hu : normSq u ≤ 2 * Wmax ^ 2 := by
    have hcc := normSq_convex_combo_le s we ge hs
    linarith
  have hz_nn : 0 ≤ normSq z := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hcs : (dot z u) ^ 2 ≤ (Real.sqrt 2 * X * Wmax) ^ 2 := by
    calc (dot z u) ^ 2 ≤ normSq z * normSq u := dot_sq_le_normSq z u
      _ ≤ X ^ 2 * (2 * Wmax ^ 2) :=
          mul_le_mul hz hu (Finset.sum_nonneg (fun i _ => sq_nonneg _)) (sq_nonneg _)
      _ = (Real.sqrt 2 * X * Wmax) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
          ring
  have hdot_le : |dot z u| ≤ Real.sqrt 2 * X * Wmax :=
    abs_le.mpr (abs_le_of_sq_le_sq' hcs (by positivity))
  have htri : |dot z u - y| ≤ |dot z u| + |y| := abs_sub (dot z u) y
  unfold predResidual
  linarith

theorem normSq_diffVec_le {D : ℕ} (z we ge : Fin D → ℝ) (X Wmax : ℝ)
    (hz : normSq z ≤ X ^ 2) (hwe : normSq we ≤ Wmax ^ 2)
    (hge : normSq ge ≤ Wmax ^ 2) :
    normSq (diffVec z we ge) ≤ (2 * X * Wmax) ^ 2 := by
  have hz_le : ∀ i : Fin D, (z i) ^ 2 ≤ X ^ 2 := fun i =>
    le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (z j)) (Finset.mem_univ i)) hz
  have hterm : ∀ i : Fin D,
      (diffVec z we ge i) ^ 2 ≤ X ^ 2 * (ge i - we i) ^ 2 := by
    intro i
    unfold diffVec
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right (hz_le i) (sq_nonneg _)
  have hsum1 : normSq (diffVec z we ge)
      ≤ ∑ i : Fin D, X ^ 2 * (ge i - we i) ^ 2 := by
    unfold normSq
    exact Finset.sum_le_sum (fun i _ => hterm i)
  have hsum2 : ∑ i : Fin D, X ^ 2 * (ge i - we i) ^ 2
      = X ^ 2 * ∑ i : Fin D, (ge i - we i) ^ 2 := by
    rw [← Finset.mul_sum]
  have hdiff_sq : ∑ i : Fin D, (ge i - we i) ^ 2 ≤ 4 * Wmax ^ 2 := by
    have hpt : ∀ i : Fin D, (ge i - we i) ^ 2 ≤ 2 * (ge i) ^ 2 + 2 * (we i) ^ 2 := by
      intro i
      have hsq : 0 ≤ (ge i + we i) ^ 2 := sq_nonneg _
      linarith
    calc ∑ i : Fin D, (ge i - we i) ^ 2
        ≤ ∑ i : Fin D, (2 * (ge i) ^ 2 + 2 * (we i) ^ 2) :=
          Finset.sum_le_sum (fun i _ => hpt i)
      _ = 2 * normSq ge + 2 * normSq we := by
          unfold normSq
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      _ ≤ 4 * Wmax ^ 2 := by linarith
  calc normSq (diffVec z we ge)
      ≤ X ^ 2 * ∑ i : Fin D, (ge i - we i) ^ 2 := by linarith [hsum1, hsum2]
    _ ≤ X ^ 2 * (4 * Wmax ^ 2) := mul_le_mul_of_nonneg_left hdiff_sq (sq_nonneg _)
    _ = (2 * X * Wmax) ^ 2 := by ring

/-- **Exact gradient norm bound** (Proposition 8(i), Step 2):
`‖∇_s ℓ_t(s)‖₂² ≤ G_B²` with `G_B = 4 * X * Wmax * (√2 * X * Wmax + Y)`. -/
theorem normSq_sqPredGrad_le {D : ℕ} (z we ge : Fin D → ℝ) (y : ℝ)
    (s : Fin D → ℝ) (X Wmax Y : ℝ)
    (hX : 0 ≤ X) (hW : 0 ≤ Wmax) (hY : 0 ≤ Y) (hs : inBox s)
    (hz : normSq z ≤ X ^ 2) (hwe : normSq we ≤ Wmax ^ 2)
    (hge : normSq ge ≤ Wmax ^ 2) (hy : |y| ≤ Y) :
    normSq (sqPredGrad z we ge y s)
      ≤ (4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) ^ 2 := by
  have ha : |predResidual z we ge y s| ≤ Real.sqrt 2 * X * Wmax + Y :=
    abs_predResidual_le z we ge y s X Wmax Y hX hW hs hz hwe hge hy
  have ha_sq : (predResidual z we ge y s) ^ 2
      ≤ (Real.sqrt 2 * X * Wmax + Y) ^ 2 := by
    have hnn : 0 ≤ Real.sqrt 2 * X * Wmax + Y := by positivity
    rw [← sq_abs (predResidual z we ge y s)]
    exact pow_le_pow_left₀ (abs_nonneg _) ha 2
  have hd_sq : normSq (diffVec z we ge) ≤ (2 * X * Wmax) ^ 2 :=
    normSq_diffVec_le z we ge X Wmax hz hwe hge
  have hfac : normSq (sqPredGrad z we ge y s)
      = 4 * (predResidual z we ge y s) ^ 2 * normSq (diffVec z we ge) := by
    unfold normSq sqPredGrad
    have hpt : ∀ i : Fin D,
        (2 * predResidual z we ge y s * diffVec z we ge i) ^ 2
          = (4 * (predResidual z we ge y s) ^ 2) * (diffVec z we ge i) ^ 2 := by
      intro i; ring
    simp_rw [hpt, ← Finset.mul_sum]
  rw [hfac]
  have hd_nn : 0 ≤ normSq (diffVec z we ge) :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  calc 4 * (predResidual z we ge y s) ^ 2 * normSq (diffVec z we ge)
      ≤ 4 * (Real.sqrt 2 * X * Wmax + Y) ^ 2 * (2 * X * Wmax) ^ 2 := by
        apply mul_le_mul
        · exact mul_le_mul_of_nonneg_left ha_sq (by norm_num)
        · exact hd_sq
        · exact hd_nn
        · positivity
    _ = (4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) ^ 2 := by ring

theorem box_diam_sq {D : ℕ} (w0 ss : Fin D → ℝ) (hw0 : inBox w0) (hss : inBox ss) :
    normSq (w0 - ss) ≤ (D : ℝ) := by
  unfold normSq
  simp only [Pi.sub_apply]
  have hpt : ∀ i : Fin D, (w0 i - ss i) ^ 2 ≤ (1 : ℝ) := by
    intro i
    have h1 := hw0 i
    have h2 := hss i
    nlinarith [h1.1, h1.2, h2.1, h2.2]
  calc ∑ i : Fin D, (w0 i - ss i) ^ 2
      ≤ ∑ _i : Fin D, (1 : ℝ) := Finset.sum_le_sum (fun i _ => hpt i)
    _ = (D : ℝ) := by simp

theorem inBox_ogd_iterates {D : ℕ}
    (g : ℕ → (Fin D → ℝ) → (Fin D → ℝ)) (w : ℕ → (Fin D → ℝ)) (η : ℝ)
    (hw0 : inBox (w 0))
    (hrec : ∀ t, w (t + 1) = projBoxD (w t - fun i => η * g t (w t) i)) :
    ∀ t, inBox (w t) := by
  intro t
  induction t with
  | zero => exact hw0
  | succ t _ =>
    rw [hrec t]
    intro i
    exact ⟨projBoxD_nonneg _ i, projBoxD_le _ i⟩

/-- **Proposition 8(i) instantiated for D-dimensional squared prediction loss**:
for any step size `η > 0`, projected gradient descent on the pull profile
`s ∈ [0,1]^D` attains regret at most `D/(2η) + η T G_B²/2` against any fixed
profile `ss ∈ [0,1]^D`, where `G_B = 4 X W_max (√2 X W_max + Y)`. -/
theorem ogd_regret_sq_loss_D {D : ℕ}
    (z we ge : ℕ → (Fin D → ℝ)) (y : ℕ → ℝ) (w : ℕ → (Fin D → ℝ))
    (η X Wmax Y : ℝ) (ss : Fin D → ℝ)
    (hη : 0 < η) (hX : 0 ≤ X) (hW : 0 ≤ Wmax) (hY : 0 ≤ Y) (T : ℕ)
    (hz : ∀ t, normSq (z t) ≤ X ^ 2)
    (hwe : ∀ t, normSq (we t) ≤ Wmax ^ 2)
    (hge : ∀ t, normSq (ge t) ≤ Wmax ^ 2)
    (hy : ∀ t, |y t| ≤ Y)
    (hrec : ∀ t, w (t + 1)
      = projBoxD (w t - fun i => η * sqPredGrad (z t) (we t) (ge t) (y t) (w t) i))
    (hw0 : inBox (w 0)) (hss : inBox ss) :
    (∑ t ∈ Finset.range T, sqPredLoss (z t) (we t) (ge t) (y t) (w t))
      - (∑ t ∈ Finset.range T, sqPredLoss (z t) (we t) (ge t) (y t) ss)
      ≤ (D : ℝ) / (2 * η)
        + η * (T : ℝ) * (4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) ^ 2 / 2 := by
  have hin : ∀ t, inBox (w t) :=
    inBox_ogd_iterates (fun t s => sqPredGrad (z t) (we t) (ge t) (y t) s) w η hw0 hrec
  have hreg := ogd_regret_box_D
    (fun t s => sqPredLoss (z t) (we t) (ge t) (y t) s)
    (fun t => sqPredGrad (z t) (we t) (ge t) (y t) (w t))
    w η (4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) ss hη T
    (fun t v _ => sqPredLoss_subgradient (z t) (we t) (ge t) (y t) v (w t))
    (fun t => normSq_sqPredGrad_le (z t) (we t) (ge t) (y t) (w t) X Wmax Y
      hX hW hY (hin t) (hz t) (hwe t) (hge t) (hy t))
    hrec hss
  have hdiam : normSq (w 0 - ss) / (2 * η) ≤ (D : ℝ) / (2 * η) :=
    div_le_div_of_nonneg_right (box_diam_sq (w 0) ss hw0 hss) (by linarith)
  linarith [hreg, hdiam]

/-- **Proposition 8(i) with optimal step size**: setting
`η = √D / (G_B √T)` yields the explicit regret bound `G_B √(D T) ≤ G_B √(2 D T)`. -/
theorem ogd_regret_sq_loss_D_opt {D : ℕ}
    (z we ge : ℕ → (Fin D → ℝ)) (y : ℕ → ℝ) (w : ℕ → (Fin D → ℝ))
    (X Wmax Y : ℝ) (ss : Fin D → ℝ)
    (hD : 0 < D) (hX : 0 < X) (hW : 0 < Wmax) (hY : 0 ≤ Y) (T : ℕ) (hT : 0 < T)
    (hz : ∀ t, normSq (z t) ≤ X ^ 2)
    (hwe : ∀ t, normSq (we t) ≤ Wmax ^ 2)
    (hge : ∀ t, normSq (ge t) ≤ Wmax ^ 2)
    (hy : ∀ t, |y t| ≤ Y)
    (hrec : ∀ t, w (t + 1)
      = projBoxD (w t - fun i =>
        (Real.sqrt (D : ℝ) / ((4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) * Real.sqrt (T : ℝ)))
          * sqPredGrad (z t) (we t) (ge t) (y t) (w t) i))
    (hw0 : inBox (w 0)) (hss : inBox ss) :
    (∑ t ∈ Finset.range T, sqPredLoss (z t) (we t) (ge t) (y t) (w t))
      - (∑ t ∈ Finset.range T, sqPredLoss (z t) (we t) (ge t) (y t) ss)
      ≤ (4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)) * Real.sqrt (2 * (D : ℝ) * (T : ℝ)) := by
  set GB : ℝ := 4 * X * Wmax * (Real.sqrt 2 * X * Wmax + Y)
  set η : ℝ := Real.sqrt (D : ℝ) / (GB * Real.sqrt (T : ℝ))
  have hDpos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  have hGBpos : 0 < GB := by
    have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    positivity
  have hηpos : 0 < η := div_pos (Real.sqrt_pos.mpr hDpos) (mul_pos hGBpos (Real.sqrt_pos.mpr hTpos))
  have hreg := ogd_regret_sq_loss_D z we ge y w η X Wmax Y ss
    hηpos hX.le hW.le hY T hz hwe hge hy hrec hw0 hss
  have hsD_ne : Real.sqrt (D : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hDpos)
  have hsT_ne : Real.sqrt (T : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hTpos)
  have hGB_ne : GB ≠ 0 := ne_of_gt hGBpos
  have hterm1 : (D : ℝ) / (2 * η) = GB * Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ) / 2 := by
    dsimp [η]
    field_simp
    exact (Real.sq_sqrt hDpos.le).symm
  have hterm2 : η * (T : ℝ) * GB ^ 2 / 2
      = GB * Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ) / 2 := by
    dsimp [η]
    field_simp
    exact (Real.sq_sqrt hTpos.le).symm
  have hsum : (D : ℝ) / (2 * η) + η * (T : ℝ) * GB ^ 2 / 2
      = GB * Real.sqrt ((D : ℝ) * (T : ℝ)) := by
    rw [hterm1, hterm2]
    have hmul : Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ) = Real.sqrt ((D : ℝ) * (T : ℝ)) :=
      (Real.sqrt_mul hDpos.le _).symm
    calc GB * Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ) / 2
          + GB * Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ) / 2
        = GB * (Real.sqrt (D : ℝ) * Real.sqrt (T : ℝ)) := by ring
      _ = GB * Real.sqrt ((D : ℝ) * (T : ℝ)) := by rw [hmul]
  have hle2 : GB * Real.sqrt ((D : ℝ) * (T : ℝ))
      ≤ GB * Real.sqrt (2 * (D : ℝ) * (T : ℝ)) := by
    apply mul_le_mul_of_nonneg_left _ hGBpos.le
    apply Real.sqrt_le_sqrt
    nlinarith [hDpos.le, hTpos.le]
  linarith [hreg, hsum, hle2]
