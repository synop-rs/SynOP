module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def loadPackedWordIdentity : String := "rust-path-v1::load_packed_u32_word"

/-- Caller safety contract for `load_packed_u32_word(p: *const u32) -> u32`:
`p` points to a live allocation, is 4-byte in-bounds, 4-byte aligned (2^2), and all 4 bytes are initialized. -/
def loadPackedWordSafety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv] =>
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        isInBounds a pv.offsetBytes.toNat 4 = true ∧
        isAligned a pv.offsetBytes.toNat 2 = true ∧
        isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take 4) = true
  | _ => False

def safetyPre (identity : String) (q : Query) : Prop :=
  if identity = loadPackedWordIdentity then loadPackedWordSafety q else False

/-- Functional postcondition: for EVERY valid caller memory and pointer satisfying
`loadPackedWordSafety`, `load_packed_u32_word` returns the exact decoded `u32` and preserves `callerMem`. -/
def loadPackedWordPost (p : Program) : Prop :=
  match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query),
      ValidEntryArgsV2 body q →
      loadPackedWordSafety q →
      match q.args with
      | [.ptr pv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i32 false)
              ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody p 0) q
              (TerminalOut.returned ⟨v, q.callerMem⟩)
      | _ => False

def specs : SpecsV2 := ⟨safetyPre, loadPackedWordPost⟩

end Spec

end
