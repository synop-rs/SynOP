module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- All 4 target functions are safe (`isUnsafe = false`), so no caller safety
precondition is required beyond `ValidEntryArgsV2`. -/
def safetyPre (_identity : String) (_q : Query) : Prop := True

/-- Functional postconditions for `&mut u64` in-place bit operations and
`&[u64]` / `&[u8]` bounds-checked slice reads. -/
def refSlicePost (p : Program) : Prop :=
  -- body_0: bitpacked_set_bit_in_place(word: &mut u64, bit: u32) -> bool
  (match Trusted.MirSemantics.getElem? p.bodies 0 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.ptr pv, .scalar bitSv] =>
        if Nat.blt bitSv.bits.toNat 64 then
          match pv.allocId with
          | none => False
          | some aid =>
            ∃ (oldSv maskSv newSv : ScalarVal) (m' : MemoryState),
              loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar oldSv)) ∧
              evalBinOp .shl (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) (.scalar bitSv) =
                .ok (.scalar maskSv) ∧
              evalBinOp .bitOr (.scalar oldSv) (.scalar maskSv) =
                .ok (.scalar newSv) ∧
              storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                ⟨aid, pv.offsetBytes.toNat⟩ (.scalar newSv) = .ok m' ∧
              BehaviorV2 (entryProgForBody p 0) q
                (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
        else
          BehaviorV2 (entryProgForBody p 0) q
            (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
      | _ => False) ∧
  -- body_1: bitpacked_clear_lowest_bit_in_place(rem: &mut u64) -> bool
  (match Trusted.MirSemantics.getElem? p.bodies 1 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.ptr pv] =>
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ (oldSv : ScalarVal),
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar oldSv)) ∧
            if Nat.beq oldSv.bits.toNat 0 then
              BehaviorV2 (entryProgForBody p 1) q
                (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
            else
              ∃ (subSv newSv : ScalarVal) (m' : MemoryState),
                evalBinOp .sub (.scalar oldSv)
                  (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) = .ok (.scalar subSv) ∧
                evalBinOp .bitAnd (.scalar oldSv) (.scalar subSv) = .ok (.scalar newSv) ∧
                storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                  ⟨aid, pv.offsetBytes.toNat⟩ (.scalar newSv) = .ok m' ∧
                BehaviorV2 (entryProgForBody p 1) q
                  (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
      | _ => False) ∧
  -- body_2: bitpacked_read_word_checked(words: &[u64], idx: usize) -> u64
  (match Trusted.MirSemantics.getElem? p.bodies 2 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.slicePtr pv len, .scalar idxSv] =>
        if Nat.blt idxSv.bits.toNat len.toNat then
          match pv.allocId with
          | none => False
          | some aid =>
            ∃ v : Val,
              loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ = .ok (some v) ∧
              BehaviorV2 (entryProgForBody p 2) q
                (TerminalOut.returned ⟨v, q.callerMem⟩)
        else
          BehaviorV2 (entryProgForBody p 2) q
            (TerminalOut.returned ⟨.scalar ⟨.i64, false, BitVec.ofNat 128 0⟩, q.callerMem⟩)
      | _ => False) ∧
  -- body_3: fp8_read_byte_checked(bytes: &[u8], idx: usize) -> u8
  (match Trusted.MirSemantics.getElem? p.bodies 3 with
  | none => False
  | some body =>
    ∀ (q : Query), ValidEntryArgsV2 body q →
      match q.args with
      | [.slicePtr pv len, .scalar idxSv] =>
        if Nat.blt idxSv.bits.toNat len.toNat then
          match pv.allocId with
          | none => False
          | some aid =>
            ∃ v : Val,
              loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i8 false)
                ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat⟩ = .ok (some v) ∧
              BehaviorV2 (entryProgForBody p 3) q
                (TerminalOut.returned ⟨v, q.callerMem⟩)
        else
          BehaviorV2 (entryProgForBody p 3) q
            (TerminalOut.returned ⟨.scalar ⟨.i8, false, BitVec.ofNat 128 0⟩, q.callerMem⟩)
      | _ => False)

def specs : SpecsV2 := ⟨safetyPre, refSlicePost⟩

end Spec

end
