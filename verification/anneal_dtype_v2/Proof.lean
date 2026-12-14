module
prelude
import Init.Data.BitVec.Lemmas
import Init.Data.Nat.Lemmas
import Init.Data.List.Lemmas
import Spec
public import Expected
import Anneal.MirWp.V2ReturnMem
import Anneal.MirWp.V2StepShield

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

private theorem ite_bool_false {α : Type u} {b : Bool} {t f : α}
    (h : b = false) : (if b = true then t else f) = f := by
  rw [h]
  rfl

private theorem nat_max_zero (n : Nat) : Nat.max n 0 = n := by
  change (if n ≤ 0 then 0 else n) = n
  cases n with
  | zero => rfl
  | succ k =>
    have hGt : ¬ (k + 1 ≤ 0) := fun h => nomatch h
    change (if k + 1 ≤ 0 then 0 else k + 1) = k + 1
    exact ite_eq_right hGt

private theorem list_drop_take_eight_len (off : Nat) (bs : List AllocByte)
    (hLe : off + 8 ≤ bs.length) :
    ((bs.drop off).take 8).length = 8 :=
  list_drop_take_len off 8 bs hLe

private theorem isSliceAllInit_take_eight (bs : List AllocByte)
    (hLen : bs.length = 8) (hInit : isSliceAllInit bs = true) :
    ∃ (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) (p0 p1 p2 p3 p4 p5 p6 p7 : Option AllocId),
      bs = [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
            .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7] := by
  match bs, hLen, hInit with
  | [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
     .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7], _, _ =>
    exact ⟨b0, b1, b2, b3, b4, b5, b6, b7, p0, p1, p2, p3, p4, p5, p6, p7, rfl⟩

private theorem decodeUInt_little_eight_lt (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) :
    decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7] < Nat.pow 2 64 := by
  unfold decodeUInt
  have hLt := natOfLeBytes_lt [b0, b1, b2, b3, b4, b5, b6, b7]
  have hEq : Nat.pow 256 [b0, b1, b2, b3, b4, b5, b6, b7].length = Nat.pow 2 64 := by
    change Nat.pow 256 8 = Nat.pow 2 64
    decide
  rw [hEq] at hLt
  exact hLt

-- ============================================================================
-- Body 0: `load_packed_u32_word(p: *const u32) -> u32`
-- ============================================================================

private theorem loadU32_ok (cm : CallerMemory) (pv : PtrVal) (aid : AllocId)
    (a : Allocation)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hBounds : isInBounds a pv.offsetBytes.toNat 4 = true)
    (hAlign : isAligned a pv.offsetBytes.toNat 2 = true)
    (hInit : isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take 4) = true) :
    ∃ sv : ScalarVal,
      loadIndirectV2 (entryMemoryWithCaller cm) (.int .i32 false)
        ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar sv)) ∧
      checkValV2 (.scalar sv) (.int .i32 false) = true := by
  unfold loadIndirectV2
  rw [show layoutOfTyV2 (.int .i32 false) = some ⟨4, 2⟩ from rfl]
  dsimp only
  have hRead : readBytes (entryMemoryWithCaller cm) ⟨aid, pv.offsetBytes.toNat⟩ 4 2 =
      .ok ((a.bytes.drop pv.offsetBytes.toNat).take 4) :=
    readBytes_ok_of_alloc (m := entryMemoryWithCaller cm) hFind hLive hBounds hAlign
  rw [hRead]
  have hLe : pv.offsetBytes.toNat + 4 ≤ a.bytes.length := by
    unfold isInBounds at hBounds
    exact Nat.le_of_ble_eq_true hBounds
  have hTakeLen := list_drop_take_four_len pv.offsetBytes.toNat a.bytes hLe
  match isSliceAllInit_take_four _ hTakeLen hInit with
  | ⟨b0, b1, b2, b3, p0, p1, p2, p3, hEq⟩ =>
    rw [hEq]
    have hTrunc := truncateBits_i32_of_lt (decodeUInt_little_four_lt b0 b1 b2 b3)
    have hBne :
        (truncateBits IntWidth.i32
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) !=
          BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) = false := by
      rw [hTrunc]
      exact bne_self_eq_false _
    have hDec : decodeValV2 profileV2TargetEndian (.int .i32 false)
        [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3] =
        .ok (some (.scalar ⟨.i32, false,
          truncateBits .i32
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3]))⟩)) := by
      change (match (if (truncateBits .i32
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) !=
            BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) then
            Except.error FaultKind.unsupported
          else
            Except.ok (Val.scalar ⟨.i32, false,
              truncateBits .i32
                (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3]))⟩)) with
        | Except.ok v => Except.ok (some v)
        | Except.error k => Except.error k) = _
      rw [ite_bool_false hBne]
    refine ⟨_, hDec, ?_⟩
    unfold checkValV2 checkVal Val.ty?
    dsimp only
    rw [hTrunc]
    have hEq' :
        (truncateBits .i32
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) ==
          BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) = true := by
      rw [hTrunc]; exact beq_self_eq_true _
    change (match (if (truncateBits .i32
          (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) ==
          BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3])) then
          some (MirTy.int .i32 false) else none) with
      | some vTy => MirTy.beq vTy (.int .i32 false)
      | none => false) = true
    rw [hEq']; rfl

private theorem loadU32_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_0 q)
    (hSafe : Spec.loadU32Safety q) :
    WellFormedV2 (entryProgForBody Captured.program 0) q ∧
    match q.args with
    | [.ptr pv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ v : Val,
          loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i32 false)
            ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
          BehaviorV2 (entryProgForBody Captured.program 0) q
            (TerminalOut.returned ⟨v, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    dsimp only at hCallerValid hArgsMatch hRefs hDisj
    unfold Spec.loadU32Safety at hSafe
    dsimp only at hSafe
    cases args with
    | nil => exact False.elim hSafe
    | cons a0 rest =>
      cases rest with
      | cons _ _ => cases a0 <;> (change False at hSafe; exact False.elim hSafe)
      | nil =>
        cases a0 with
        | scalar _ | slicePtr _ _ | vec _ _ _ | boxPtr _ | rangeTo _
        | rangeFrom _ | range _ _
        | optionVal _ | bool _ | char _ | ordering _ | unit | enumVal _ _
        | tuple _ | array _ | bytes _ | adtVal _ _ | dynPtr _ _ | dynMeta _ => exact False.elim hSafe
        | ptr pv =>
          dsimp only at hSafe
          cases hAid : pv.allocId with
          | none => rw [hAid] at hSafe; exact False.elim hSafe
          | some aid =>
            rw [hAid] at hSafe
            dsimp only at hSafe
            match hSafe with
            | ⟨a, hFind, hLive, hBounds, hAlign, hInit⟩ =>
              match loadU32_ok cm pv aid a hFind hLive hBounds hAlign hInit with
              | ⟨sv, hLoad, hVWf⟩ =>
                have hEntryEq0 :
                    entryMemoryForArgsV2 cm
                      ((Captured.body_0.locals.drop 1).take Captured.body_0.argumentCount)
                      [.ptr pv] = entryMemoryWithCaller cm := by
                  apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
                  dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
                  rw [hAid]
                  dsimp only [Option.getD]
                  rw [nat_max_zero aid]
                  exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
                have hStep0 :
                    initStateV2 (entryProgForBody Captured.program 0) ⟨[.ptr pv], cm⟩ =
                      .ok (stateV2
                        (frameV2 0 0 0 [.immediate none, .immediate (some (.ptr pv))])
                        cm (entryMemoryWithCaller cm)) := by
                  rw [← hEntryEq0]
                  exact initStateV2_ok_of (p := entryProgForBody Captured.program 0)
                    (q := ⟨[.ptr pv], cm⟩) (body := Captured.body_0)
                    rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
                    hArgsMatch hRefs hDisj
                have hReadP : readPlaceV2 Captured.body_0.locals
                    [.immediate none, .immediate (some (.ptr pv))]
                    (entryMemoryWithCaller cm) false ⟨1, [.deref]⟩ =
                    .ok (.int .i32 false, some (.scalar sv),
                      [.immediate none, .immediate (some (.ptr pv))],
                      entryMemoryWithCaller cm) := by
                  unfold readPlaceV2
                  change (match pv.allocId with
                    | none => _
                    | some aid =>
                      match loadIndirectV2 (entryMemoryWithCaller cm)
                          (MirTy.int IntWidth.i32 false) ⟨aid, pv.offsetBytes.toNat⟩ with
                      | Except.error k => Except.error k
                      | Except.ok optVal =>
                        Except.ok (MirTy.int IntWidth.i32 false, optVal,
                          [LocalSlot.immediate none, LocalSlot.immediate (some (Val.ptr pv))],
                          entryMemoryWithCaller cm)) = _
                  rw [hAid]; dsimp only; rw [hLoad]
                have hStep1 : evalStepV2 (entryProgForBody Captured.program 0)
                    (stateV2
                      (frameV2 0 0 0 [.immediate none, .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) =
                    .step (stateV2
                      (frameV2 0 0 1
                        [.immediate (some (Val.scalar sv)), .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) := by
                  refine evalStepV2_assign_local rfl rfl rfl rfl ?_
                    (writePlaceDestV2_immediate_ok
                      (locals := [.immediate none, .immediate (some (.ptr pv))]) hVWf rfl rfl)
                  unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadP]; rfl
                have hStep2 : evalStepV2 (entryProgForBody Captured.program 0)
                    (stateV2
                      (frameV2 0 0 1
                        [.immediate (some (Val.scalar sv)), .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) =
                    .done (.returned ⟨.scalar sv, cm⟩) := by
                  change StepResult.done
                    (TerminalOut.returned
                      ⟨.scalar sv,
                        extractReturnMemoryV2 cm (entryMemoryWithCaller cm) _⟩) = _
                  rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
                have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
                  (runsV2_step hStep1 (runsV2_done hStep2 rfl))
                refine ⟨hRes.1, ?_⟩
                dsimp only; rw [hAid]
                exact ⟨.scalar sv, hLoad, hRes.2⟩

-- ============================================================================
-- Body 1: `load_bitpacked_u64_word(p: *const u64) -> u64`
-- ============================================================================

private theorem loadU64_ok (cm : CallerMemory) (pv : PtrVal) (aid : AllocId)
    (a : Allocation)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hBounds : isInBounds a pv.offsetBytes.toNat 8 = true)
    (hAlign : isAligned a pv.offsetBytes.toNat 3 = true)
    (hInit : isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take 8) = true) :
    ∃ sv : ScalarVal,
      loadIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
        ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar sv)) ∧
      checkValV2 (.scalar sv) (.int .i64 false) = true := by
  unfold loadIndirectV2
  rw [show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
  dsimp only
  have hRead : readBytes (entryMemoryWithCaller cm) ⟨aid, pv.offsetBytes.toNat⟩ 8 3 =
      .ok ((a.bytes.drop pv.offsetBytes.toNat).take 8) :=
    readBytes_ok_of_alloc (m := entryMemoryWithCaller cm) hFind hLive hBounds hAlign
  rw [hRead]
  have hLe : pv.offsetBytes.toNat + 8 ≤ a.bytes.length := by
    unfold isInBounds at hBounds
    exact Nat.le_of_ble_eq_true hBounds
  have hTakeLen := list_drop_take_eight_len pv.offsetBytes.toNat a.bytes hLe
  match isSliceAllInit_take_eight _ hTakeLen hInit with
  | ⟨b0, b1, b2, b3, b4, b5, b6, b7, p0, p1, p2, p3, p4, p5, p6, p7, hEq⟩ =>
    rw [hEq]
    have hTrunc := truncateBits_i64_ofNat_lt (decodeUInt_little_eight_lt b0 b1 b2 b3 b4 b5 b6 b7)
    have hBne :
        (truncateBits IntWidth.i64
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7])) !=
          BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7])) = false := by
      rw [hTrunc]
      exact bne_self_eq_false _
    have hDec : decodeValV2 profileV2TargetEndian (.int .i64 false)
        [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
         .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7] =
        .ok (some (.scalar ⟨.i64, false,
          truncateBits .i64
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7]))⟩)) := by
      unfold decodeValV2 decodeVal evalConstLit
      dsimp only [layoutOfTyV2, profileV2TargetEndian, initBytes?, IntWidth.byteSize]
      rw [ite_bool_false hBne]
      rfl
    refine ⟨_, hDec, ?_⟩
    unfold checkValV2 checkVal Val.ty? ScalarVal.wf
    dsimp only
    rw [hTrunc]
    have hEq' :
        (truncateBits .i64
            (BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7])) ==
          BitVec.ofNat 128 (decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7])) = true := by
      rw [hTrunc]; exact beq_self_eq_true _
    rw [hEq']; rfl

private theorem loadU64_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_1 q)
    (hSafe : Spec.loadU64Safety q) :
    WellFormedV2 (entryProgForBody Captured.program 1) q ∧
    match q.args with
    | [.ptr pv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ v : Val,
          loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
            ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some v) ∧
          BehaviorV2 (entryProgForBody Captured.program 1) q
            (TerminalOut.returned ⟨v, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    dsimp only at hCallerValid hArgsMatch hRefs hDisj
    unfold Spec.loadU64Safety at hSafe
    dsimp only at hSafe
    cases args with
    | nil => exact False.elim hSafe
    | cons a0 rest =>
      cases rest with
      | cons _ _ => cases a0 <;> (change False at hSafe; exact False.elim hSafe)
      | nil =>
        cases a0 with
        | scalar _ | slicePtr _ _ | vec _ _ _ | boxPtr _ | rangeTo _
        | rangeFrom _ | range _ _
        | optionVal _ | bool _ | char _ | ordering _ | unit | enumVal _ _
        | tuple _ | array _ | bytes _ | adtVal _ _ | dynPtr _ _ | dynMeta _ => exact False.elim hSafe
        | ptr pv =>
          dsimp only at hSafe
          cases hAid : pv.allocId with
          | none => rw [hAid] at hSafe; exact False.elim hSafe
          | some aid =>
            rw [hAid] at hSafe
            dsimp only at hSafe
            match hSafe with
            | ⟨a, hFind, hLive, hBounds, hAlign, hInit⟩ =>
              match loadU64_ok cm pv aid a hFind hLive hBounds hAlign hInit with
              | ⟨sv, hLoad, hVWf⟩ =>
                have hEntryEq1 :
                    entryMemoryForArgsV2 cm
                      ((Captured.body_1.locals.drop 1).take Captured.body_1.argumentCount)
                      [.ptr pv] = entryMemoryWithCaller cm := by
                  apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
                  dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
                  rw [hAid]
                  dsimp only [Option.getD]
                  rw [nat_max_zero aid]
                  exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
                have hStep0 :
                    initStateV2 (entryProgForBody Captured.program 1) ⟨[.ptr pv], cm⟩ =
                      .ok (stateV2
                        (frameV2 1 0 0 [.immediate none, .immediate (some (.ptr pv))])
                        cm (entryMemoryWithCaller cm)) := by
                  rw [← hEntryEq1]
                  exact initStateV2_ok_of (p := entryProgForBody Captured.program 1)
                    (q := ⟨[.ptr pv], cm⟩) (body := Captured.body_1)
                    rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
                    hArgsMatch hRefs hDisj
                have hReadP : readPlaceV2 Captured.body_1.locals
                    [.immediate none, .immediate (some (.ptr pv))]
                    (entryMemoryWithCaller cm) false ⟨1, [.deref]⟩ =
                    .ok (.int .i64 false, some (.scalar sv),
                      [.immediate none, .immediate (some (.ptr pv))],
                      entryMemoryWithCaller cm) := by
                  unfold readPlaceV2
                  change (match pv.allocId with
                    | none => _
                    | some aid =>
                      match loadIndirectV2 (entryMemoryWithCaller cm)
                          (MirTy.int IntWidth.i64 false) ⟨aid, pv.offsetBytes.toNat⟩ with
                      | Except.error k => Except.error k
                      | Except.ok optVal =>
                        Except.ok (MirTy.int IntWidth.i64 false, optVal,
                          [LocalSlot.immediate none, LocalSlot.immediate (some (Val.ptr pv))],
                          entryMemoryWithCaller cm)) = _
                  rw [hAid]; dsimp only; rw [hLoad]
                have hStep1 : evalStepV2 (entryProgForBody Captured.program 1)
                    (stateV2
                      (frameV2 1 0 0 [.immediate none, .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) =
                    .step (stateV2
                      (frameV2 1 0 1
                        [.immediate (some (Val.scalar sv)), .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) := by
                  refine evalStepV2_assign_local rfl rfl rfl rfl ?_
                    (writePlaceDestV2_immediate_ok
                      (locals := [.immediate none, .immediate (some (.ptr pv))]) hVWf rfl rfl)
                  unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadP]; rfl
                have hStep2 : evalStepV2 (entryProgForBody Captured.program 1)
                    (stateV2
                      (frameV2 1 0 1
                        [.immediate (some (Val.scalar sv)), .immediate (some (.ptr pv))])
                      cm (entryMemoryWithCaller cm)) =
                    .done (.returned ⟨.scalar sv, cm⟩) := by
                  change StepResult.done
                    (TerminalOut.returned
                      ⟨.scalar sv,
                        extractReturnMemoryV2 cm (entryMemoryWithCaller cm) _⟩) = _
                  rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
                have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
                  (runsV2_step hStep1 (runsV2_done hStep2 rfl))
                refine ⟨hRes.1, ?_⟩
                dsimp only; rw [hAid]
                exact ⟨.scalar sv, hLoad, hRes.2⟩

-- ============================================================================
-- Bodies 2 & 3: `store_packed_u32_word` & `store_bitpacked_u64_word`
-- ============================================================================

private theorem bool_and_true_inv {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a with
  | false => cases h
  | true => exact ⟨rfl, h⟩

private theorem encodeValV2_scalar_ok {w : IntWidth} {sv : ScalarVal}
    (hCheck : checkValV2 (.scalar sv) (.int w false) = true) :
    encodeValV2 profileV2TargetEndian (.int w false) (.scalar sv) =
      .ok ((encodeUInt TargetEndian.little w.byteSize sv.bits.toNat).map
        (fun b => AllocByte.init b none)) := by
  unfold encodeValV2
  rw [ite_bool_false (by rw [hCheck]; rfl)]
  dsimp only [profileV2TargetEndian]
  unfold encodeVal
  have hCheck1 : checkVal (.scalar sv) (.int w false) = true := hCheck
  rw [ite_bool_false (by rw [hCheck1]; rfl)]

private theorem storeWord_ok {w : IntWidth} {nBytes alignLog2 : Nat}
    (cm : CallerMemory) (pv : PtrVal) (aid : AllocId) (a : Allocation) (sv : ScalarVal)
    (hLay : layoutOfTyV2 (.int w false) = some ⟨nBytes, alignLog2⟩)
    (hLen : ((encodeUInt TargetEndian.little w.byteSize sv.bits.toNat).map
      (fun b => AllocByte.init b none)).length = nBytes)
    (hPos : Nat.beq nBytes 0 = false)
    (hCheck : checkValV2 (.scalar sv) (.int w false) = true)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hMut : a.mutability = .mut)
    (hBounds : isInBounds a pv.offsetBytes.toNat nBytes = true)
    (hAlign : isAligned a pv.offsetBytes.toNat alignLog2 = true) :
    ∃ m' : MemoryState,
      storeIndirectV2 (entryMemoryWithCaller cm) (.int w false)
        ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' := by
  unfold storeIndirectV2
  rw [hLay]
  dsimp only
  rw [encodeValV2_scalar_ok hCheck]
  dsimp only
  have hB : isInBounds a pv.offsetBytes.toNat
      ((encodeUInt TargetEndian.little w.byteSize sv.bits.toNat).map
        (fun b => AllocByte.init b none)).length = true := by
    rw [hLen]; exact hBounds
  have hP : Nat.beq
      ((encodeUInt TargetEndian.little w.byteSize sv.bits.toNat).map
        (fun b => AllocByte.init b none)).length 0 = false := by
    rw [hLen]; exact hPos
  rw [writeBytes_nonempty_ok_of_alloc (m := entryMemoryWithCaller cm) hP hFind hLive hMut hB hAlign]
  exact ⟨_, rfl⟩

private theorem storeU32_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_2 q)
    (hSafe : Spec.storeU32Safety q) :
    WellFormedV2 (entryProgForBody Captured.program 2) q ∧
    match q.args with
    | [.ptr pv, .scalar sv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ m' : MemoryState,
          storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i32 false)
            ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' ∧
          BehaviorV2 (entryProgForBody Captured.program 2) q
            (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    dsimp only at hCallerValid hArgsMatch hRefs hDisj
    unfold Spec.storeU32Safety at hSafe
    dsimp only at hSafe
    cases args with
    | nil => exact False.elim hSafe
    | cons a0 rest =>
      cases rest with
      | nil => cases a0 <;> (change False at hSafe; exact False.elim hSafe)
      | cons a1 rest2 =>
        cases rest2 with
        | cons _ _ => cases a0 <;> cases a1 <;> (change False at hSafe; exact False.elim hSafe)
        | nil =>
          cases a0 with
          | ptr pv =>
            cases a1 with
            | scalar sv =>
              dsimp only at hSafe
              cases hAid : pv.allocId with
              | none => rw [hAid] at hSafe; exact False.elim hSafe
              | some aid =>
                rw [hAid] at hSafe
                dsimp only at hSafe
                match hSafe with
                | ⟨a, hFind, hLive, hMut, hBounds, hAlign⟩ =>
                  have hCheckV : checkValV2 (.scalar sv) (.int .i32 false) = true := by
                    have hM : checkArgsMatchV2 [.ptr pv, .scalar sv]
                        [.rawPtr .mut (.int .i32 false), .int .i32 false] = true := hArgsMatch
                    dsimp only [checkArgsMatchV2] at hM
                    let ⟨_, hM1⟩ := bool_and_true_inv hM
                    exact (bool_and_true_inv hM1).1
                  have hLen4 : ((encodeUInt TargetEndian.little IntWidth.i32.byteSize sv.bits.toNat).map
                      (fun b => AllocByte.init b none)).length = 4 := rfl
                  match storeWord_ok (w := .i32) (nBytes := 4) (alignLog2 := 2)
                      cm pv aid a sv rfl hLen4 rfl hCheckV hFind hLive hMut hBounds hAlign with
                  | ⟨m', hStore⟩ =>
                    have hEntryEq :
                        entryMemoryForArgsV2 cm
                          ((Captured.body_2.locals.drop 1).take Captured.body_2.argumentCount)
                          [.ptr pv, .scalar sv] = entryMemoryWithCaller cm := by
                      apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
                      dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
                      rw [hAid]; dsimp only [Option.getD]
                      rw [nat_max_zero 0, nat_max_zero aid]
                      exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
                    let l0 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let l1 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate none]
                    let l2 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate (some (.scalar sv))]
                    let l3 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate none]
                    let l4 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let l5 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let p2 := entryProgForBody Captured.program 2
                    have hStep0 : initStateV2 p2 ⟨[.ptr pv, .scalar sv], cm⟩ =
                        .ok (stateV2 (frameV2 2 0 0 l0) cm (entryMemoryWithCaller cm)) := by
                      rw [← hEntryEq]
                      exact initStateV2_ok_of (p := p2) (q := ⟨[.ptr pv, .scalar sv], cm⟩)
                        (body := Captured.body_2)
                        rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
                        hArgsMatch hRefs hDisj
                    have hStep1 : evalStepV2 p2 (stateV2 (frameV2 2 0 0 l0) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 2 0 1 l1) cm (entryMemoryWithCaller cm)) := by
                      exact (evalStepV2_stmt rfl rfl rfl).trans
                        (evalStatementV2_storageLive rfl rfl rfl rfl)
                    have hStep2 : evalStepV2 p2 (stateV2 (frameV2 2 0 1 l1) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 2 0 2 l2) cm (entryMemoryWithCaller cm)) := by
                      refine evalStepV2_assign_local rfl rfl rfl rfl rfl
                        (writePlaceDestV2_immediate_ok (locals := l1) hCheckV rfl rfl)
                    have hStep3 : evalStepV2 p2 (stateV2 (frameV2 2 0 2 l2) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 2 0 3 l3) cm m') := by
                      refine (evalStepV2_stmt rfl rfl rfl).trans ?_
                      unfold evalStatementV2
                      dsimp only
                      rw [show placeStaticTyV2 Captured.body_2.locals ⟨1, [.deref]⟩ = some (.int .i32 false) from rfl]
                      dsimp only
                      rw [show resolvePlaceDestV2 Captured.body_2.locals l2 (entryMemoryWithCaller cm)
                            ⟨1, [.deref]⟩ (.int .i32 false) = .ok (.deref (.int .i32 false) ⟨4, 2⟩ pv) from rfl]
                      dsimp only
                      rw [show evalRvalueV2 Captured.body_2.locals l2 (entryMemoryWithCaller cm)
                            (.int .i32 false) (.use (.move ⟨3, []⟩)) Captured.body_2.vtables =
                            .ok (.scalar sv, l3, entryMemoryWithCaller cm) from rfl]
                      dsimp only
                      rw [writePlaceDestV2_deref_ok hCheckV hAid hFind hLive hMut hStore]
                      dsimp only
                      rfl
                    have hStep4 : evalStepV2 p2 (stateV2 (frameV2 2 0 3 l3) cm m') =
                        .step (stateV2 (frameV2 2 0 4 l4) cm m') := by
                      refine (evalStepV2_stmt rfl rfl rfl).trans ?_
                      unfold evalStatementV2; dsimp only [deallocateLocal]; rfl
                    have hStep5 : evalStepV2 p2 (stateV2 (frameV2 2 0 4 l4) cm m') =
                        .step (stateV2 (frameV2 2 0 5 l5) cm m') := by
                      refine evalStepV2_assign_local rfl rfl rfl rfl rfl
                        (writePlaceDestV2_immediate_ok (locals := l4) rfl rfl rfl)
                    have hStep6 : evalStepV2 p2 (stateV2 (frameV2 2 0 5 l5) cm m') =
                        .done (.returned ⟨.unit, extractReturnMemoryV2 cm m' []⟩) := by
                      rfl
                    have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
                      (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
                        (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_done hStep6 rfl))))))
                    refine ⟨hRes.1, ?_⟩
                    dsimp only; rw [hAid]
                    exact ⟨m', hStore, hRes.2⟩
            | _ => exact False.elim hSafe
          | _ => exact False.elim hSafe

private theorem storeU64_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_3 q)
    (hSafe : Spec.storeU64Safety q) :
    WellFormedV2 (entryProgForBody Captured.program 3) q ∧
    match q.args with
    | [.ptr pv, .scalar sv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ m' : MemoryState,
          storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
            ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' ∧
          BehaviorV2 (entryProgForBody Captured.program 3) q
            (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    dsimp only at hCallerValid hArgsMatch hRefs hDisj
    unfold Spec.storeU64Safety at hSafe
    dsimp only at hSafe
    cases args with
    | nil => exact False.elim hSafe
    | cons a0 rest =>
      cases rest with
      | nil => cases a0 <;> (change False at hSafe; exact False.elim hSafe)
      | cons a1 rest2 =>
        cases rest2 with
        | cons _ _ => cases a0 <;> cases a1 <;> (change False at hSafe; exact False.elim hSafe)
        | nil =>
          cases a0 with
          | ptr pv =>
            cases a1 with
            | scalar sv =>
              dsimp only at hSafe
              cases hAid : pv.allocId with
              | none => rw [hAid] at hSafe; exact False.elim hSafe
              | some aid =>
                rw [hAid] at hSafe
                dsimp only at hSafe
                match hSafe with
                | ⟨a, hFind, hLive, hMut, hBounds, hAlign⟩ =>
                  have hCheckV : checkValV2 (.scalar sv) (.int .i64 false) = true := by
                    have hM : checkArgsMatchV2 [.ptr pv, .scalar sv]
                        [.rawPtr .mut (.int .i64 false), .int .i64 false] = true := hArgsMatch
                    dsimp only [checkArgsMatchV2] at hM
                    let ⟨_, hM1⟩ := bool_and_true_inv hM
                    exact (bool_and_true_inv hM1).1
                  have hLen8 : ((encodeUInt TargetEndian.little IntWidth.i64.byteSize sv.bits.toNat).map
                      (fun b => AllocByte.init b none)).length = 8 := rfl
                  match storeWord_ok (w := .i64) (nBytes := 8) (alignLog2 := 3)
                      cm pv aid a sv rfl hLen8 rfl hCheckV hFind hLive hMut hBounds hAlign with
                  | ⟨m', hStore⟩ =>
                    have hEntryEq :
                        entryMemoryForArgsV2 cm
                          ((Captured.body_3.locals.drop 1).take Captured.body_3.argumentCount)
                          [.ptr pv, .scalar sv] = entryMemoryWithCaller cm := by
                      apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
                      dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
                      rw [hAid]; dsimp only [Option.getD]
                      rw [nat_max_zero 0, nat_max_zero aid]
                      exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
                    let l0 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let l1 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate none]
                    let l2 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate (some (.scalar sv))]
                    let l3 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .immediate none]
                    let l4 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let l5 : List LocalSlot :=
                      [.immediate (some .unit), .immediate (some (.ptr pv)), .immediate (some (.scalar sv)), .dead]
                    let p3 := entryProgForBody Captured.program 3
                    have hStep0 : initStateV2 p3 ⟨[.ptr pv, .scalar sv], cm⟩ =
                        .ok (stateV2 (frameV2 3 0 0 l0) cm (entryMemoryWithCaller cm)) := by
                      rw [← hEntryEq]
                      exact initStateV2_ok_of (p := p3) (q := ⟨[.ptr pv, .scalar sv], cm⟩)
                        (body := Captured.body_3)
                        rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
                        hArgsMatch hRefs hDisj
                    have hStep1 : evalStepV2 p3 (stateV2 (frameV2 3 0 0 l0) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 3 0 1 l1) cm (entryMemoryWithCaller cm)) := by
                      exact (evalStepV2_stmt rfl rfl rfl).trans
                        (evalStatementV2_storageLive rfl rfl rfl rfl)
                    have hStep2 : evalStepV2 p3 (stateV2 (frameV2 3 0 1 l1) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 3 0 2 l2) cm (entryMemoryWithCaller cm)) := by
                      refine evalStepV2_assign_local rfl rfl rfl rfl rfl
                        (writePlaceDestV2_immediate_ok (locals := l1) hCheckV rfl rfl)
                    have hStep3 : evalStepV2 p3 (stateV2 (frameV2 3 0 2 l2) cm (entryMemoryWithCaller cm)) =
                        .step (stateV2 (frameV2 3 0 3 l3) cm m') := by
                      refine (evalStepV2_stmt rfl rfl rfl).trans ?_
                      unfold evalStatementV2
                      dsimp only
                      rw [show placeStaticTyV2 Captured.body_3.locals ⟨1, [.deref]⟩ = some (.int .i64 false) from rfl]
                      dsimp only
                      rw [show resolvePlaceDestV2 Captured.body_3.locals l2 (entryMemoryWithCaller cm)
                            ⟨1, [.deref]⟩ (.int .i64 false) = .ok (.deref (.int .i64 false) ⟨8, 3⟩ pv) from rfl]
                      dsimp only
                      rw [show evalRvalueV2 Captured.body_3.locals l2 (entryMemoryWithCaller cm)
                            (.int .i64 false) (.use (.move ⟨3, []⟩)) Captured.body_3.vtables =
                            .ok (.scalar sv, l3, entryMemoryWithCaller cm) from rfl]
                      dsimp only
                      rw [writePlaceDestV2_deref_ok hCheckV hAid hFind hLive hMut hStore]
                      dsimp only
                      rfl
                    have hStep4 : evalStepV2 p3 (stateV2 (frameV2 3 0 3 l3) cm m') =
                        .step (stateV2 (frameV2 3 0 4 l4) cm m') := by
                      refine (evalStepV2_stmt rfl rfl rfl).trans ?_
                      unfold evalStatementV2; dsimp only [deallocateLocal]; rfl
                    have hStep5 : evalStepV2 p3 (stateV2 (frameV2 3 0 4 l4) cm m') =
                        .step (stateV2 (frameV2 3 0 5 l5) cm m') := by
                      refine evalStepV2_assign_local rfl rfl rfl rfl rfl
                        (writePlaceDestV2_immediate_ok (locals := l4) rfl rfl rfl)
                    have hStep6 : evalStepV2 p3 (stateV2 (frameV2 3 0 5 l5) cm m') =
                        .done (.returned ⟨.unit, extractReturnMemoryV2 cm m' []⟩) := by
                      rfl
                    have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
                      (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
                        (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_done hStep6 rfl))))))
                    refine ⟨hRes.1, ?_⟩
                    dsimp only; rw [hAid]
                    exact ⟨m', hStore, hRes.2⟩
            | _ => exact False.elim hSafe
          | _ => exact False.elim hSafe

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro defId body hFound
    cases defId with
    | zero =>
      have hEq : Captured.body_0 = body := Option.some.inj hFound
      subst hEq
      refine ⟨hFound, rfl, fun q hValid hSafe => ?_⟩
      exact (loadU32_correct q hValid (hSafe rfl)).1
    | succ id =>
      cases id with
      | zero =>
        have hEq : Captured.body_1 = body := Option.some.inj hFound
        subst hEq
        refine ⟨hFound, rfl, fun q hValid hSafe => ?_⟩
        exact (loadU64_correct q hValid (hSafe rfl)).1
      | succ id =>
        cases id with
        | zero =>
          have hEq : Captured.body_2 = body := Option.some.inj hFound
          subst hEq
          refine ⟨hFound, rfl, fun q hValid hSafe => ?_⟩
          exact (storeU32_correct q hValid (hSafe rfl)).1
        | succ id =>
          cases id with
          | zero =>
            have hEq : Captured.body_3 = body := Option.some.inj hFound
            subst hEq
            refine ⟨hFound, rfl, fun q hValid hSafe => ?_⟩
            exact (storeU64_correct q hValid (hSafe rfl)).1
          | succ _ => cases hFound
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro q hValid hSafe
      exact (loadU32_correct q hValid hSafe).2
    · intro q hValid hSafe
      exact (loadU64_correct q hValid hSafe).2
    · intro q hValid hSafe
      exact (storeU32_correct q hValid hSafe).2
    · intro q hValid hSafe
      exact (storeU64_correct q hValid hSafe).2

end Proof
