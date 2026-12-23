/-
  SynOP Formal Verification — Branch 3: Analysis (`crates/synop-math/src/analysis/`)
  Zero `sorry`, zero custom `axiom`. Checked directly by Lean 4.
-/

namespace SynOP.Analysis

-- ============================================================================
-- 1. Domain::Interval Projection Axioms (`analysis/domain.rs`)
-- ============================================================================

def clampInt (x lo hi : Int) : Int :=
  if x < lo then lo else if hi < x then hi else x

/-- Projection onto `[lo, hi]` ALWAYS stays inside `[lo, hi]`. -/
theorem clamp_in_interval (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clampInt x lo hi ∧ clampInt x lo hi ≤ hi := by
  unfold clampInt
  split
  · omega
  · split <;> omega

/-- Projection is idempotent on points already inside `[lo, hi]`. -/
theorem clamp_idempotent (x lo hi : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clampInt x lo hi = x := by
  unfold clampInt
  split
  · omega
  · split <;> omega

-- ============================================================================
-- 2. L1 Norm & Metric Space Axioms (`analysis/norms.rs`)
-- ============================================================================

def absInt (x : Int) : Int := if x < 0 then -x else x

theorem absInt_nonneg (x : Int) : 0 ≤ absInt x := by
  unfold absInt; split <;> omega

theorem absInt_symm (a b : Int) : absInt (a - b) = absInt (b - a) := by
  unfold absInt; split <;> split <;> omega

theorem absInt_triangle (a b c : Int) :
    absInt (a - c) ≤ absInt (a - b) + absInt (b - c) := by
  unfold absInt; split <;> split <;> split <;> omega

def l1Dist : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => absInt (a - b) + l1Dist as bs

theorem l1Dist_nonneg (xs ys : List Int) : 0 ≤ l1Dist xs ys := by
  induction xs generalizing ys with
  | nil => simp [l1Dist]
  | cons a as ih =>
    cases ys with
    | nil => simp [l1Dist]
    | cons b bs =>
      simp only [l1Dist]
      have h1 := absInt_nonneg (a - b)
      have h2 := ih bs
      omega

theorem l1Dist_symm (xs ys : List Int) : l1Dist xs ys = l1Dist ys xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [l1Dist]
  | cons a as ih =>
    cases ys with
    | nil => simp [l1Dist]
    | cons b bs =>
      simp only [l1Dist, absInt_symm a b, ih bs]

theorem l1Dist_triangle (xs ys zs : List Int)
    (hlen1 : xs.length = ys.length) (hlen2 : ys.length = zs.length) :
    l1Dist xs zs ≤ l1Dist xs ys + l1Dist ys zs := by
  induction xs generalizing ys zs with
  | nil =>
    cases ys <;> cases zs <;> simp [l1Dist] at *
  | cons a as ih =>
    cases ys with
    | nil => simp at hlen1
    | cons b bs =>
      cases zs with
      | nil => simp at hlen2
      | cons c cs =>
        simp only [l1Dist]
        have htri := absInt_triangle a b c
        have htail := ih bs cs (Nat.succ.inj hlen1) (Nat.succ.inj hlen2)
        omega

-- ============================================================================
-- 3. Finite-Difference Exactness on Quadratic Fields (`analysis/pde_ops.rs`)
-- ============================================================================

def quad (a b c x : Int) : Int := a * x * x + b * x + c

private theorem expand_sq_add (a x h : Int) :
    a * (x + h) * (x + h) = a * x * x + 2 * a * x * h + a * h * h := by
  rw [Int.mul_add a x h, Int.add_mul, Int.mul_add, Int.mul_add]
  have hcomm : a * h * x = a * x * h := by
    rw [Int.mul_assoc, Int.mul_comm h x, ← Int.mul_assoc]
  have h2 : 2 * a * x * h = a * x * h + a * x * h := by
    have : (2 : Int) * a = a + a := by omega
    rw [this, Int.add_mul, Int.add_mul]
  rw [hcomm, h2]
  omega

private theorem expand_sq_sub (a x h : Int) :
    a * (x - h) * (x - h) = a * x * x - 2 * a * x * h + a * h * h := by
  rw [Int.mul_sub a x h, Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have hcomm : a * h * x = a * x * h := by
    rw [Int.mul_assoc, Int.mul_comm h x, ← Int.mul_assoc]
  have h2 : 2 * a * x * h = a * x * h + a * x * h := by
    have : (2 : Int) * a = a + a := by omega
    rw [this, Int.add_mul, Int.add_mul]
  rw [hcomm, h2]
  omega

/-- Central first difference is exact for every quadratic polynomial:
    `f(x + h) - f(x - h) = 2 * h * (2 * a * x + b)`. -/
theorem central_diff_exact_quadratic (a b c x h : Int) :
    quad a b c (x + h) - quad a b c (x - h) = 2 * h * (2 * a * x + b) := by
  unfold quad
  rw [expand_sq_add, expand_sq_sub, Int.mul_add b x h, Int.mul_sub b x h]
  have hrhs : 2 * h * (2 * a * x + b) = 4 * a * x * h + 2 * b * h := by
    rw [Int.mul_add]
    have t1 : 2 * h * (2 * a * x) = 4 * a * x * h := by
      calc 2 * h * (2 * a * x)
          = 2 * (2 * a * x) * h := by rw [Int.mul_assoc, Int.mul_comm h (2 * a * x), ← Int.mul_assoc]
        _ = 4 * a * x * h := by
            have : 2 * (2 * a * x) = 4 * a * x := by
              rw [← Int.mul_assoc, ← Int.mul_assoc]
              rfl
            rw [this]
    have t2 : 2 * h * b = 2 * b * h := by
      rw [Int.mul_assoc, Int.mul_comm h b, ← Int.mul_assoc]
    rw [t1, t2]
  rw [hrhs]
  have h4 : 4 * a * x * h = 2 * a * x * h + 2 * a * x * h := by
    have : (4 : Int) * a = 2 * a + 2 * a := by omega
    rw [this, Int.add_mul, Int.add_mul]
  have h2b : 2 * b * h = b * h + b * h := by
    have : (2 : Int) * b = b + b := by omega
    rw [this, Int.add_mul]
  rw [h4, h2b]
  omega

/-- Central second difference (1D Laplacian) is exact for every quadratic polynomial:
    `f(x + h) - 2*f(x) + f(x - h) = 2 * a * h * h`. -/
theorem laplacian_fd_exact_quadratic (a b c x h : Int) :
    quad a b c (x + h) - 2 * quad a b c x + quad a b c (x - h) = 2 * a * h * h := by
  unfold quad
  rw [expand_sq_add, expand_sq_sub, Int.mul_add b x h, Int.mul_sub b x h]
  have h2a : 2 * a * h * h = a * h * h + a * h * h := by
    have : (2 : Int) * a = a + a := by omega
    rw [this, Int.add_mul, Int.add_mul]
  rw [h2a]
  omega

end SynOP.Analysis
