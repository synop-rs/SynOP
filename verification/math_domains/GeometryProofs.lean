/-
  SynOP Formal Verification — Branch 2: Geometry (`crates/synop-math/src/geometry/`)
  Zero `sorry`, zero custom `axiom`. Checked directly by Lean 4.
-/

namespace SynOP.Geometry

-- ============================================================================
-- 1. Exterior Algebra: Wedge Product & 3D Hodge Star (`geometry/exterior.rs`)
-- ============================================================================

def wedge (u v : Fin n → Int) (i j : Fin n) : Int :=
  u i * v j - u j * v i

theorem wedge_antisymmetric (u v : Fin n → Int) (i j : Fin n) :
    wedge u v i j = -(wedge u v j i) := by
  simp [wedge]
  omega

theorem wedge_diag_zero (u v : Fin n → Int) (i : Fin n) :
    wedge u v i i = 0 := by
  simp [wedge]

theorem wedge_self_zero (u : Fin n → Int) (i j : Fin n) :
    wedge u u i j = 0 := by
  simp [wedge, Int.mul_comm]

/-- 3D Hodge star dual `*(ω) = [ω_{12}, ω_{20}, ω_{01}]`. -/
def hodgeDual3d (w : Fin 3 → Fin 3 → Int) : Fin 3 → Int
  | ⟨0, _⟩ => w ⟨1, by omega⟩ ⟨2, by omega⟩
  | ⟨1, _⟩ => w ⟨2, by omega⟩ ⟨0, by omega⟩
  | ⟨2, _⟩ => w ⟨0, by omega⟩ ⟨1, by omega⟩

/-- Standard 3D Euclidean cross product `u × v`. -/
def cross3d (u v : Fin 3 → Int) : Fin 3 → Int
  | ⟨0, _⟩ => u ⟨1, by omega⟩ * v ⟨2, by omega⟩ - u ⟨2, by omega⟩ * v ⟨1, by omega⟩
  | ⟨1, _⟩ => u ⟨2, by omega⟩ * v ⟨0, by omega⟩ - u ⟨0, by omega⟩ * v ⟨2, by omega⟩
  | ⟨2, _⟩ => u ⟨0, by omega⟩ * v ⟨1, by omega⟩ - u ⟨1, by omega⟩ * v ⟨0, by omega⟩

/-- Exact Hodge-cross identity: `*(u ∧ v) = u × v` componentwise. -/
theorem hodge_dual_wedge_eq_cross (u v : Fin 3 → Int) (k : Fin 3) :
    hodgeDual3d (wedge u v) k = cross3d u v k := by
  match k with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl

def dot3 (a b : Fin 3 → Int) : Int :=
  a ⟨0, by omega⟩ * b ⟨0, by omega⟩ +
  a ⟨1, by omega⟩ * b ⟨1, by omega⟩ +
  a ⟨2, by omega⟩ * b ⟨2, by omega⟩

/-- Orthogonality: `⟨u, *(u ∧ v)⟩ = 0`. -/
theorem hodge_dual_orthogonal_left (u v : Fin 3 → Int) :
    dot3 u (hodgeDual3d (wedge u v)) = 0 := by
  simp only [dot3, hodgeDual3d, wedge]
  have h1 : u ⟨0, by omega⟩ * (u ⟨1, by omega⟩ * v ⟨2, by omega⟩ - u ⟨2, by omega⟩ * v ⟨1, by omega⟩) =
      u ⟨0, by omega⟩ * u ⟨1, by omega⟩ * v ⟨2, by omega⟩ - u ⟨0, by omega⟩ * u ⟨2, by omega⟩ * v ⟨1, by omega⟩ := by
    rw [Int.mul_sub, ← Int.mul_assoc, ← Int.mul_assoc]
  have h2 : u ⟨1, by omega⟩ * (u ⟨2, by omega⟩ * v ⟨0, by omega⟩ - u ⟨0, by omega⟩ * v ⟨2, by omega⟩) =
      u ⟨1, by omega⟩ * u ⟨2, by omega⟩ * v ⟨0, by omega⟩ - u ⟨0, by omega⟩ * u ⟨1, by omega⟩ * v ⟨2, by omega⟩ := by
    rw [Int.mul_sub, ← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm (u ⟨1, by omega⟩) (u ⟨0, by omega⟩)]
  have h3 : u ⟨2, by omega⟩ * (u ⟨0, by omega⟩ * v ⟨1, by omega⟩ - u ⟨1, by omega⟩ * v ⟨0, by omega⟩) =
      u ⟨0, by omega⟩ * u ⟨2, by omega⟩ * v ⟨1, by omega⟩ - u ⟨1, by omega⟩ * u ⟨2, by omega⟩ * v ⟨0, by omega⟩ := by
    rw [Int.mul_sub, ← Int.mul_assoc, ← Int.mul_assoc,
        Int.mul_comm (u ⟨2, by omega⟩) (u ⟨0, by omega⟩),
        Int.mul_comm (u ⟨2, by omega⟩) (u ⟨1, by omega⟩)]
  rw [h1, h2, h3]
  omega

-- ============================================================================
-- 2. Riemann Curvature Tensor Antisymmetry (`geometry/curvature.rs`)
-- ============================================================================

/-- 4-index Riemann curvature component:
    `R^l_{ijk} = (dΓ[j,l,i,k] - dΓ[k,l,i,j]) + (quad[l,i,j,k] - quad[l,i,k,j])`. -/
def riemannComponent
    (dGamma : Nat → Nat → Nat → Nat → Int)
    (quadTerm : Nat → Nat → Nat → Nat → Int)
    (l i j k : Nat) : Int :=
  (dGamma j l i k - dGamma k l i j) + (quadTerm l i j k - quadTerm l i k j)

/-- Exact antisymmetry in the last two indices: `R^l_{ijk} + R^l_{ikj} = 0`. -/
theorem riemann_antisymmetric_jk
    (dGamma quadTerm : Nat → Nat → Nat → Nat → Int) (l i j k : Nat) :
    riemannComponent dGamma quadTerm l i j k +
    riemannComponent dGamma quadTerm l i k j = 0 := by
  simp [riemannComponent]
  omega

-- ============================================================================
-- 3. Manifold Tangent Space Projection (`geometry/manifolds.rs`)
-- ============================================================================

/-- On the unit sphere (`⟨x, x⟩ = 1`), the tangent projection `g_tan = g - ⟨x, g⟩ x`
    satisfies `⟨x, g_tan⟩ = 0` identically. -/
theorem sphere_tangent_proj_orthogonal
    (x0 x1 x2 g0 g1 g2 : Int)
    (hUnit : x0 * x0 + x1 * x1 + x2 * x2 = 1) :
    let d := x0 * g0 + x1 * g1 + x2 * g2
    x0 * (g0 - d * x0) + x1 * (g1 - d * x1) + x2 * (g2 - d * x2) = 0 := by
  intro d
  have hstep :
      x0 * (g0 - d * x0) + x1 * (g1 - d * x1) + x2 * (g2 - d * x2) =
      (x0 * g0 + x1 * g1 + x2 * g2) - d * (x0 * x0 + x1 * x1 + x2 * x2) := by
    have a0 : x0 * (g0 - d * x0) = x0 * g0 - d * (x0 * x0) := by
      rw [Int.mul_sub, ← Int.mul_assoc, Int.mul_comm x0 d, Int.mul_assoc]
    have a1 : x1 * (g1 - d * x1) = x1 * g1 - d * (x1 * x1) := by
      rw [Int.mul_sub, ← Int.mul_assoc, Int.mul_comm x1 d, Int.mul_assoc]
    have a2 : x2 * (g2 - d * x2) = x2 * g2 - d * (x2 * x2) := by
      rw [Int.mul_sub, ← Int.mul_assoc, Int.mul_comm x2 d, Int.mul_assoc]
    rw [a0, a1, a2, Int.mul_add, Int.mul_add]
    omega
  rw [hstep, hUnit, Int.mul_one]
  exact Int.sub_self d

end SynOP.Geometry
