module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def loadU32Identity : String := "rust-path-v1::load_packed_u32_word"
def loadU64Identity : String := "rust-path-v1::load_bitpacked_u64_word"
def storeU32Identity : String := "rust-path-v1::store_packed_u32_word"
def storeU64Identity : String := "rust-path-v1::store_bitpacked_u64_word"

/-- Caller safety contract for `load_packed_u32_word(p: *const u32) -> u32`. -/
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

/-- Caller safety contract for `load_bitpacked_u64_word(p: *const u64) -> u64`. -/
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

/-- Caller safety contract for `store_packed_u32_word(p: *mut u32, v: u32)`:
live, mutable, 4-byte in-bounds, 4-byte aligned (2^2). -/
def storeU32Safety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv, .scalar _] =>
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        a.mutability = .mut ∧
        isInBounds a pv.offsetBytes.toNat 4 = true ∧
        isAligned a pv.offsetBytes.toNat 2 = true
  | _ => False

/-- Caller safety contract for `store_bitpacked_u64_word(p: *mut u64, v: u64)`:
live, mutable, 8-byte in-bounds, 8-byte aligned (2^3). -/
def storeU64Safety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv, .scalar _] =>
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        a.mutability = .mut ∧
        isInBounds a pv.offsetBytes.toNat 8 = true ∧
        isAligned a pv.offsetBytes.toNat 3 = true
  | _ => False

def safetyPre (identity : String) (q : Query) : Prop :=
  if identity = loadU32Identity then loadU32Safety q
  else if identity = loadU64Identity then loadU64Safety q
  else if identity = storeU32Identity then storeU32Safety q
  else if identity = storeU64Identity then storeU64Safety q
  else False

/-- Functional postconditions for all 4 `unsafe` raw-pointer load & store primitives. -/
def loadStoreWordsPost (p : Program) : Prop :=
  (match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → loadU32Safety q →
      match q.args with
      | [.ptr pv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i32 false)
              ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody p 0) q (TerminalOut.returned ⟨v, q.callerMem⟩)
      | _ => False) ∧
  (match Trusted.MirSemantics.getElem? p.bodies 1 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → loadU64Safety q →
      match q.args with
      | [.ptr pv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody p 1) q (TerminalOut.returned ⟨v, q.callerMem⟩)
      | _ => False) ∧
  (match Trusted.MirSemantics.getElem? p.bodies 2 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → storeU32Safety q →
      match q.args with
      | [.ptr pv, .scalar sv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ m' : MemoryState,
            storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i32 false)
              ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' ∧
            BehaviorV2 (entryProgForBody p 2) q
              (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
      | _ => False) ∧
  (match Trusted.MirSemantics.getElem? p.bodies 3 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → storeU64Safety q →
      match q.args with
      | [.ptr pv, .scalar sv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ m' : MemoryState,
            storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' ∧
            BehaviorV2 (entryProgForBody p 3) q
              (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
      | _ => False)

def specs : SpecsV2 := ⟨safetyPre, loadStoreWordsPost⟩

end Spec

end
