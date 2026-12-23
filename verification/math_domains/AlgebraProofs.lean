/-
  SynOP Formal Verification — Branch 1: Algebra (`crates/synop-math/src/algebra/`)
  Zero `sorry`, zero custom `axiom`. Checked directly by Lean 4.
-/

namespace SynOP.Algebra

-- ============================================================================
-- 1. Finite Field / Modular Ring (`algebra/finite_field.rs`)
-- ============================================================================

def modAdd (m a b : Nat) : Nat := (a + b) % m
def modMul (m a b : Nat) : Nat := (a * b) % m

theorem modAdd_comm (m a b : Nat) : modAdd m a b = modAdd m b a := by
  simp [modAdd, Nat.add_comm]

theorem modAdd_assoc (m a b c : Nat) :
    modAdd m (modAdd m a b) c = modAdd m a (modAdd m b c) := by
  simp [modAdd, Nat.add_assoc]

theorem modMul_comm (m a b : Nat) : modMul m a b = modMul m b a := by
  simp [modMul, Nat.mul_comm]

theorem modMul_assoc (m a b c : Nat) :
    modMul m (modMul m a b) c = modMul m a (modMul m b c) := by
  simp [modMul, Nat.mul_assoc]

theorem modMul_left_distrib (m a b c : Nat) :
    modMul m a (modAdd m b c) = modAdd m (modMul m a b) (modMul m a c) := by
  unfold modMul modAdd
  calc
    a * ((b + c) % m) % m
      = (a % m * ((b + c) % m % m)) % m := Nat.mul_mod a ((b + c) % m) m
    _ = (a % m * ((b + c) % m)) % m := by rw [Nat.mod_mod]
    _ = (a * (b + c)) % m := (Nat.mul_mod a (b + c) m).symm
    _ = (a * b + a * c) % m := by rw [Nat.mul_add]
    _ = ((a * b) % m + (a * c) % m) % m := Nat.add_mod (a * b) (a * c) m

/-- Additive inverse in Z/mZ: `(a + (m - a % m)) % m = 0` for any `m > 0`. -/
theorem modAdd_inv (m a : Nat) (hm : 0 < m) :
    modAdd m a (m - a % m) = 0 := by
  unfold modAdd
  have hlt : a % m < m := Nat.mod_lt a hm
  rw [Nat.add_mod]
  cases h0 : a % m with
  | zero =>
    simp [Nat.mod_self]
  | succ k =>
    have hsub : m - (k + 1) < m := by omega
    rw [Nat.mod_eq_of_lt hsub]
    have hsum : (k + 1) + (m - (k + 1)) = m := by omega
    rw [hsum, Nat.mod_self]

private theorem dvd_sub_of_mod_eq {m a b : Nat} (hab : a ≤ b) (h : a % m = b % m) :
    m ∣ (b - a) := by
  have hdiv : b - a = m * (b / m - a / m) := by
    have ha := Nat.div_add_mod a m
    have hb := Nat.div_add_mod b m
    have hle : a / m ≤ b / m := Nat.div_le_div_right hab
    rw [Nat.mul_sub]
    omega
  exact ⟨b / m - a / m, hdiv⟩

private theorem mod_eq_of_dvd_sub {m a b : Nat} (hab : a ≤ b) (hd : m ∣ (b - a)) :
    a % m = b % m := by
  rcases hd with ⟨k, hk⟩
  have hba : b = a + m * k := by omega
  rw [hba, Nat.add_mul_mod_self_left]

/-- Chinese Remainder Theorem uniqueness: if `x ≡ y (mod m1)` and `x ≡ y (mod m2)`
    with `gcd m1 m2 = 1`, then `x ≡ y (mod m1 * m2)`. -/
theorem crt_uniqueness (m1 m2 x y : Nat)
    (hcop : Nat.Coprime m1 m2)
    (h1 : x % m1 = y % m1)
    (h2 : x % m2 = y % m2) :
    x % (m1 * m2) = y % (m1 * m2) := by
  have aux : ∀ a b : Nat, a ≤ b → a % m1 = b % m1 → a % m2 = b % m2 →
      a % (m1 * m2) = b % (m1 * m2) := by
    intro a b hab ha1 ha2
    have hd1 : m1 ∣ (b - a) := dvd_sub_of_mod_eq hab ha1
    have hd2 : m2 ∣ (b - a) := dvd_sub_of_mod_eq hab ha2
    have hd12 : (m1 * m2) ∣ (b - a) := hcop.mul_dvd_of_dvd_of_dvd hd1 hd2
    exact mod_eq_of_dvd_sub hab hd12
  rcases Nat.le_total x y with hxy | hyx
  · exact aux x y hxy h1 h2
  · exact (aux y x hyx h1.symm h2.symm).symm

-- ============================================================================
-- 2. Lie Algebra so(3) Hat Operator (`algebra/lie_groups.rs`)
-- ============================================================================

structure Vec3 where
  x : Int
  y : Int
  z : Int

structure Mat3 where
  m00 : Int
  m01 : Int
  m02 : Int
  m10 : Int
  m11 : Int
  m12 : Int
  m20 : Int
  m21 : Int
  m22 : Int

/-- Hat map `ω ↦ [ω]_×` in `so(3)`. -/
def hat (w : Vec3) : Mat3 :=
  { m00 := 0,    m01 := -w.z, m02 := w.y,
    m10 := w.z,  m11 := 0,    m12 := -w.x,
    m20 := -w.y, m21 := w.x,  m22 := 0 }

def matTranspose (A : Mat3) : Mat3 :=
  { m00 := A.m00, m01 := A.m10, m02 := A.m20,
    m10 := A.m01, m11 := A.m11, m12 := A.m21,
    m20 := A.m02, m21 := A.m12, m22 := A.m22 }

def matNeg (A : Mat3) : Mat3 :=
  { m00 := -A.m00, m01 := -A.m01, m02 := -A.m02,
    m10 := -A.m10, m11 := -A.m11, m12 := -A.m12,
    m20 := -A.m20, m21 := -A.m21, m22 := -A.m22 }

def matVecMul (A : Mat3) (v : Vec3) : Vec3 :=
  { x := A.m00 * v.x + A.m01 * v.y + A.m02 * v.z,
    y := A.m10 * v.x + A.m11 * v.y + A.m12 * v.z,
    z := A.m20 * v.x + A.m21 * v.y + A.m22 * v.z }

/-- `so(3)` Lie algebra skew-symmetry: `(hat ω)^T = -(hat ω)`. -/
theorem hat_skew_symmetric (w : Vec3) :
    matTranspose (hat w) = matNeg (hat w) := by
  cases w
  simp [matTranspose, matNeg, hat]

/-- Rotation axis invariance: `[ω]_× · ω = 0`. -/
theorem hat_axis_invariance (w : Vec3) :
    matVecMul (hat w) w = ⟨0, 0, 0⟩ := by
  cases w with
  | mk x y z =>
    simp only [matVecMul, hat, Int.zero_mul, Int.zero_add, Int.add_zero, Int.neg_mul]
    congr 1
    · rw [Int.mul_comm y z]; omega
    · rw [Int.mul_comm z x]; omega
    · rw [Int.mul_comm y x]; omega

end SynOP.Algebra
