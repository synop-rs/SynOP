module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def loadU32Identity : String := "rust-path-v1::load_packed_u32_word"
def loadU64Identity : String := "rust-path-v1::load_bitpacked_u64_word"

/-- Caller safety contract for `load_packed_u32_word(p: *const u32) -> u32`:
live, 4-byte in-bounds, 4-byte aligned (2^2), 4-byte all-init. -/
def loadU32Safety (q : Query) : Prop :=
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

/-- Caller safety contract for `load_bitpacked_u64_word(p: *const u64) -> u64`:
live, 8-byte in-bounds, 8-byte aligned (2^3), 8-byte all-init. -/
def loadU64Safety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv] =>
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        isInBounds a pv.offsetBytes.toNat 8 = true ∧
        isAligned a pv.offsetBytes.toNat 3 = true ∧
        isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take 8) = true
  | _ => False

def safetyPre (identity : String) (q : Query) : Prop :=
  if identity = loadU32Identity then loadU32Safety q
  else if identity = loadU64Identity then loadU64Safety q
  else False

/-- Functional postconditions for both 4B (`u32`) and 8B (`u64`) raw-pointer loads. -/
def loadWordsPost (p : Program) : Prop :=
  (match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query),
      ValidEntryArgsV2 body q →
      loadU32Safety q →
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
      | _ => False) ∧
  (match Trusted.MirSemantics.getElem? p.bodies 1 with
  | none => False
  | some body =>
    ∀ (q : Query),
      ValidEntryArgsV2 body q →
      loadU64Safety q →
      match q.args with
      | [.ptr pv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody p 1) q
              (TerminalOut.returned ⟨v, q.callerMem⟩)
      | _ => False)

def specs : SpecsV2 := ⟨safetyPre, loadWordsPost⟩

end Spec

end
