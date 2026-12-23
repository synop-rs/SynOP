/-
  SynOP Formal Verification — Mathematical Hierarchy & Tensor Domain Control
  (`crates/synop-math/src/math_hierarchy/` + `crates/synop-math/src/math_domain/`)
  Zero `sorry`, zero custom `axiom`. Checked directly by Lean 4.
-/

namespace SynOP.MathDomain

-- ============================================================================
-- 1. Strict Acyclic Architecture DAG (`algebra -> geometry -> analysis -> ...`)
-- ============================================================================

inductive Layer where
  | L0Compute
  | Algebra
  | Geometry
  | Analysis
  | Probability
  | MathHierarchy
  | MathDomain
  deriving DecidableEq

def layerRank : Layer → Nat
  | .L0Compute     => 0
  | .Algebra       => 1
  | .Geometry      => 2
  | .Analysis      => 3
  | .Probability   => 4
  | .MathHierarchy => 5
  | .MathDomain    => 6

/-- Allowed static dependency edge `Dep a b` meaning module `b` depends on module `a`. -/
inductive Dep : Layer → Layer → Prop where
  | l0_to_alg  : Dep .L0Compute .Algebra
  | l0_to_geo  : Dep .L0Compute .Geometry
  | l0_to_ana  : Dep .L0Compute .Analysis
  | l0_to_prob : Dep .L0Compute .Probability
  | alg_to_geo : Dep .Algebra .Geometry
  | geo_to_ana : Dep .Geometry .Analysis
  | alg_to_h   : Dep .Algebra .MathHierarchy
  | geo_to_h   : Dep .Geometry .MathHierarchy
  | ana_to_h   : Dep .Analysis .MathHierarchy
  | prob_to_h  : Dep .Probability .MathHierarchy
  | h_to_dom   : Dep .MathHierarchy .MathDomain
  | ana_to_dom : Dep .Analysis .MathDomain

theorem dep_strictly_increases_rank {a b : Layer} (h : Dep a b) :
    layerRank a < layerRank b := by
  cases h <;> decide

/-- Transitive dependency path in the SynOP module graph. -/
inductive DepPath : Layer → Layer → Prop where
  | single : Dep a b → DepPath a b
  | step   : Dep a b → DepPath b c → DepPath a c

theorem depPath_strictly_increases_rank {a b : Layer} (h : DepPath a b) :
    layerRank a < layerRank b := by
  induction h with
  | single hab => exact dep_strictly_increases_rank hab
  | step hab _ ih => exact Nat.lt_trans (dep_strictly_increases_rank hab) ih

/-- Acyclicity theorem: NO module in SynOP can transitively depend on itself. -/
theorem architecture_dag_acyclic (x : Layer) : ¬ DepPath x x := by
  intro hcycle
  have hlt := depPath_strictly_increases_rank hcycle
  exact Nat.lt_irrefl (layerRank x) hlt

/-- Strict non-interference: `Geometry` NEVER depends (directly or transitively) on `Analysis`. -/
theorem geometry_independent_of_analysis : ¬ DepPath .Analysis .Geometry := by
  intro h
  have hlt := depPath_strictly_increases_rank h
  simp [layerRank] at hlt

-- ============================================================================
-- 2. MathBranch Differential Policy & AnalyticScope Guard
-- ============================================================================

inductive MathBranch where
  | Algebra
  | Geometry
  | Analysis
  | Probability
  | Optimization
  | Bridge
  deriving DecidableEq

def supportsDifferential : MathBranch → Bool
  | .Analysis => true
  | _         => false

def canTrackInAnalyticScope : MathBranch → Bool
  | .Algebra => false
  | _        => true

theorem algebra_never_differentiated :
    supportsDifferential .Algebra = false ∧ canTrackInAnalyticScope .Algebra = false :=
  ⟨rfl, rfl⟩

-- ============================================================================
-- 3. MathTensor<S> Axiom Preservation & MathBridge Soundness
-- ============================================================================

structure MathSpaceSpec (α : Type) where
  branch : MathBranch
  axiomPred : α → Prop

/-- A `MathTensor` carries a raw value `val` together with a proof `valid` that it
    satisfies the declared space's axiom predicate. -/
structure MathTensor {α : Type} (S : MathSpaceSpec α) where
  val : α
  valid : S.axiomPred val

/-- Guarded `try_map`: returns `some` iff the transformed value still satisfies `S.axiomPred`. -/
def tryMap {α : Type} {S : MathSpaceSpec α}
    (dec : ∀ x, Decidable (S.axiomPred x))
    (t : MathTensor S) (f : α → α) : Option (MathTensor S) :=
  let y := f t.val
  if h : S.axiomPred y then some ⟨y, h⟩ else none

/-- Soundness of `tryMap`: every accepted output is guaranteed to satisfy `S.axiomPred`. -/
theorem tryMap_sound {α : Type} {S : MathSpaceSpec α}
    (dec : ∀ x, Decidable (S.axiomPred x))
    (t : MathTensor S) (f : α → α) (res : MathTensor S)
    (_h : tryMap dec t f = some res) :
    S.axiomPred res.val :=
  res.valid

/-- Cross-branch `MathBridge`: transforms `Src` into `Dst` only when both source and target
    axioms hold, without merging `Src` and `Dst` into one inheritance class. -/
def liftVia {α β : Type} {Src : MathSpaceSpec α} {Dst : MathSpaceSpec β}
    (decDst : ∀ y, Decidable (Dst.axiomPred y))
    (t : MathTensor Src) (morph : α → β) : Option (MathTensor Dst) :=
  let y := morph t.val
  if h : Dst.axiomPred y then some ⟨y, h⟩ else none

theorem liftVia_preserves_both_axioms {α β : Type}
    {Src : MathSpaceSpec α} {Dst : MathSpaceSpec β}
    (decDst : ∀ y, Decidable (Dst.axiomPred y))
    (t : MathTensor Src) (morph : α → β) (out : MathTensor Dst)
    (_h : liftVia decDst t morph = some out) :
    Src.axiomPred t.val ∧ Dst.axiomPred out.val :=
  ⟨t.valid, out.valid⟩

/-- `AnalyticScope::track_in_space` blocks `MathBranch.Algebra` unconditionally. -/
def trackInAnalyticScope {α : Type} {S : MathSpaceSpec α} (t : MathTensor S) : Option α :=
  if canTrackInAnalyticScope S.branch then some t.val else none

theorem trackInAnalyticScope_blocks_algebra {α : Type} {S : MathSpaceSpec α}
    (hAlg : S.branch = .Algebra) (t : MathTensor S) :
    trackInAnalyticScope t = none := by
  simp [trackInAnalyticScope, hAlg, canTrackInAnalyticScope]

end SynOP.MathDomain
