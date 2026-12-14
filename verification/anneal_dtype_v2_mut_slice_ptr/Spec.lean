module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def loadU64AtIdentity : String := "rust-path-v1::load_bitpacked_u64_at"
def storeU64AtIdentity : String := "rust-path-v1::store_bitpacked_u64_at"

/-- Caller safety contract for `unsafe fn load_bitpacked_u64_at(p: *const u64, idx: usize) -> u64`:
`idx * 8 < isize::MAX`, non-wrapping offset, live allocation, 8-byte in-bounds,
8-byte aligned, and initialized at `p + idx * 8`. -/
def loadU64AtSafety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv, .scalar idxSv] =>
    Nat.blt (idxSv.bits.toNat * 8) isizeMaxBytes = true ∧
    Nat.blt (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) (Nat.pow 2 64) = true ∧
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 8 = true ∧
        isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 3 = true ∧
        isSliceAllInit ((a.bytes.drop (pv.offsetBytes.toNat + idxSv.bits.toNat * 8)).take 8) = true
  | _ => False

/-- Caller safety contract for `unsafe fn store_bitpacked_u64_at(p: *mut u64, idx: usize, val: u64)`:
`idx * 8 < isize::MAX`, non-wrapping offset, live mutable allocation, 8-byte in-bounds,
and 8-byte aligned at `p + idx * 8`. -/
def storeU64AtSafety (q : Query) : Prop :=
  match q.args with
  | [.ptr pv, .scalar idxSv, .scalar _] =>
    Nat.blt (idxSv.bits.toNat * 8) isizeMaxBytes = true ∧
    Nat.blt (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) (Nat.pow 2 64) = true ∧
    match pv.allocId with
    | none => False
    | some aid =>
      ∃ a : Allocation,
        findAllocation aid q.callerMem.allocations = some a ∧
        a.live = true ∧
        a.mutability = .mut ∧
        isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 8 = true ∧
        isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 3 = true
  | _ => False

def safetyPre (identity : String) (q : Query) : Prop :=
  if identity = loadU64AtIdentity then loadU64AtSafety q
  else if identity = storeU64AtIdentity then storeU64AtSafety q
  else True

/-- Functional postconditions for mutable slice writes and indexed raw-pointer load/store. -/
def mutSlicePtrPost (p : Program) : Prop :=
  -- body_0: bitpacked_write_word_checked(words: &mut [u64], idx: usize, val: u64) -> bool
  (match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.slicePtr pv len, .scalar idxSv, .scalar valSv] =>
        if Nat.blt idxSv.bits.toNat len.toNat then
          match pv.allocId with
          | none => False
          | some aid =>
            ∃ m' : MemoryState,
              storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ (.scalar valSv) = .ok m' ∧
              BehaviorV2 (entryProgForBody p 0) q
                (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
        else
          BehaviorV2 (entryProgForBody p 0) q
            (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
      | _ => False) ∧
  -- body_1: fp8_write_byte_checked(bytes: &mut [u8], idx: usize, val: u8) -> bool
  (match Trusted.MirSemantics.getElem? p.bodies 1 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.slicePtr pv len, .scalar idxSv, .scalar valSv] =>
        if Nat.blt idxSv.bits.toNat len.toNat then
          match pv.allocId with
          | none => False
          | some aid =>
            ∃ m' : MemoryState,
              storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i8 false)
                ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat⟩ (.scalar valSv) = .ok m' ∧
              BehaviorV2 (entryProgForBody p 1) q
                (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
        else
          BehaviorV2 (entryProgForBody p 1) q
            (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
      | _ => False) ∧
  -- body_2: unsafe fn load_bitpacked_u64_at(p: *const u64, idx: usize) -> u64
  (match Trusted.MirSemantics.getElem? p.bodies 2 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → loadU64AtSafety q →
      match q.args with
      | [.ptr pv, .scalar idxSv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody p 2) q
              (TerminalOut.returned ⟨v, q.callerMem⟩)
      | _ => False) ∧
  -- body_3: unsafe fn store_bitpacked_u64_at(p: *mut u64, idx: usize, val: u64)
  (match Trusted.MirSemantics.getElem? p.bodies 3 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q → storeU64AtSafety q →
      match q.args with
      | [.ptr pv, .scalar idxSv, .scalar valSv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ m' : MemoryState,
            storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ (.scalar valSv) = .ok m' ∧
            BehaviorV2 (entryProgForBody p 3) q
              (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
      | _ => False)

def specs : SpecsV2 := ⟨safetyPre, mutSlicePtrPost⟩

end Spec

end
