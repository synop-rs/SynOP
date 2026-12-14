module
prelude
import Init.Data.BitVec.Lemmas
import Init.Data.Int.Order
import Init.Data.Nat.Lemmas
import Init.Data.List.Lemmas
import Spec
public import Expected
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory.Refs
import Anneal.MirWp.V2ReturnMem
import Anneal.MirWp.V2StepShield

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

-- ============================================================================
-- Shared arithmetic, boolean, memory, and validity lemmas
-- ============================================================================

private theorem if_bool_true {α : Type u} {t e : α} {inst : Decidable (true = true)} :
    @ite α (true = true) inst t e = t := by
  cases inst with
  | isTrue _ => rfl
  | isFalse h => exact False.elim (h rfl)

private theorem if_bool_false {α : Type u} {t e : α} {inst : Decidable (false = true)} :
    @ite α (false = true) inst t e = e := by
  cases inst with
  | isTrue h => cases h
  | isFalse _ => rfl

private theorem bool_and_true_inv {a b : Bool} (h : (a && b) = true) :
    a = true ∧ b = true := by
  cases a <;> cases b <;> first | exact ⟨rfl, rfl⟩ | cases h

private theorem nat_le_max_right (a b : Nat) : b ≤ Nat.max a b := by
  change b ≤ (if a ≤ b then b else a)
  exact if h : a ≤ b then (ite_eq_left h).symm ▸ Nat.le_refl b
    else (ite_eq_right h).symm ▸ Nat.le_of_lt (Nat.lt_of_not_le h)

private theorem nat_max_zero (n : Nat) : Nat.max n 0 = n := by
  change (if n ≤ 0 then 0 else n) = n
  cases n with
  | zero => rfl
  | succ k =>
    have hGt : ¬ (k + 1 ≤ 0) := fun h => nomatch h
    change (if k + 1 ≤ 0 then 0 else k + 1) = k + 1
    exact ite_eq_right hGt

private theorem nat_lt_of_blt {a b : Nat} (h : Nat.blt a b = true) : a < b :=
  Nat.le_of_ble_eq_true h

private theorem nat_blt_of_lt {a b : Nat} (h : a < b) : Nat.blt a b = true :=
  Nat.ble_eq_true_of_le h

private theorem decide_int_ofNat_lt (a b : Nat) :
    decide (Int.ofNat a < Int.ofNat b) = Nat.blt a b := by
  cases h : Nat.blt a b with
  | true => exact decide_eq_true (Int.ofNat_lt.mpr (nat_lt_of_blt h))
  | false =>
    have hNot : ¬ (a < b) := fun hLt => by
      have hT := nat_blt_of_lt hLt
      rw [hT] at h; cases h
    exact decide_eq_false (fun hInt => hNot (Int.ofNat_lt.mp hInt))

private theorem checkArgsMatchV2_triple_inv {args : List Val} {t0 t1 t2 : MirTy}
    (h : checkArgsMatchV2 args [t0, t1, t2] = true) :
    ∃ v0 v1 v2 : Val,
      args = [v0, v1, v2] ∧
      checkValV2 v0 t0 = true ∧
      checkValV2 v1 t1 = true ∧
      checkValV2 v2 t2 = true := by
  cases args with
  | nil => unfold checkArgsMatchV2 at h; cases h
  | cons v0 rest =>
    unfold checkArgsMatchV2 at h
    let ⟨h0, hRest⟩ := bool_and_true_inv h
    let ⟨v1, v2, hEq, h1, h2⟩ := checkArgsMatchV2_pair_inv hRest
    subst hEq
    exact ⟨v0, v1, v2, rfl, h0, h1, h2⟩

private theorem checkValV2_int_inv {v : Val} {w : IntWidth} {s : Bool}
    (h : checkValV2 v (.int w s) = true) :
    ∃ sv : ScalarVal,
      v = .scalar sv ∧
      sv.width = w ∧
      sv.signed = s ∧
      truncateBits w sv.bits = sv.bits := by
  cases v with
  | scalar sv =>
    unfold checkValV2 checkVal Val.ty? ScalarVal.wf at h
    dsimp only at h
    cases hEq : (truncateBits sv.width sv.bits == sv.bits) with
    | false => rw [hEq] at h; cases h
    | true =>
      rw [hEq] at h
      unfold MirTy.beq at h
      let ⟨hW, hS⟩ := bool_and_true_inv h
      have hW' : sv.width = w := by
        cases hw1 : sv.width <;> cases hw2 : w <;> rw [hw1, hw2] at hW <;> cases hW <;> rfl
      have hS' : sv.signed = s := by
        cases hs1 : sv.signed <;> cases hs2 : s <;> rw [hs1, hs2] at hS <;> cases hS <;> rfl
      subst hW' hS'
      exact ⟨sv, rfl, rfl, rfl, eq_of_beq hEq⟩
  | boxPtr _ opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | optionVal opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | ptr _ | slicePtr _ _ | dynPtr _ _ | dynMeta _ | vec _ _ _
  | rangeTo _ | rangeFrom _ | range _ _ | bool _ | char _
  | ordering _ | unit | enumVal _ _ | adtVal _ _ | tuple _ | array _ | bytes _ =>
    unfold checkValV2 at h; cases h

private theorem checkValV2_scalar_of_trunc (w : IntWidth) (s : Bool) (bits : BitVec 128)
    (hT : truncateBits w bits = bits) :
    checkValV2 (.scalar ⟨w, s, bits⟩) (.int w s) = true := by
  unfold checkValV2 checkVal Val.ty? ScalarVal.wf
  dsimp only
  have hBeq : (truncateBits w bits == bits) = true := by
    rw [hT]; exact beq_self_eq_true _
  rw [hBeq]
  unfold MirTy.beq
  cases w <;> cases s <;> rfl

private theorem checkValV2_ref_slice_inv {v : Val} {m : Mutability} {elem : MirTy}
    (h : checkValV2 v (.ref m (.slice elem)) = true) :
    ∃ (pv : PtrVal) (len : UInt64), v = .slicePtr pv len ∧ pv.width = .isize := by
  cases v with
  | slicePtr pv len =>
    unfold checkValV2 at h
    cases hw : pv.width with
    | isize => exact ⟨pv, len, rfl, hw⟩
    | i8 | i16 | i32 | i64 | i128 => rw [hw] at h; cases h
  | boxPtr _ opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | optionVal opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | scalar _ | ptr _ | dynPtr _ _ | dynMeta _ | vec _ _ _
  | rangeTo _ | rangeFrom _ | range _ _ | bool _ | char _
  | ordering _ | unit | enumVal _ _ | adtVal _ _ | tuple _ | array _ | bytes _ =>
    unfold checkValV2 at h; cases h

private theorem checkValV2_rawPtr_u64_inv {v : Val} {m : Mutability}
    (h : checkValV2 v (.rawPtr m (.int .i64 false)) = true) :
    ∃ pv : PtrVal, v = .ptr pv ∧ pv.width = .isize := by
  cases v with
  | ptr pv =>
    unfold checkValV2 at h
    cases hw : pv.width with
    | isize => exact ⟨pv, rfl, hw⟩
    | i8 | i16 | i32 | i64 | i128 => rw [hw] at h; cases h
  | boxPtr _ opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | optionVal opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | scalar _ | slicePtr _ _ | dynPtr _ _ | dynMeta _ | vec _ _ _
  | rangeTo _ | rangeFrom _ | range _ _ | bool _ | char _
  | ordering _ | unit | enumVal _ _ | adtVal _ _ | tuple _ | array _ | bytes _ =>
    unfold checkValV2 at h; cases h

private theorem decodeScalar_unsigned (sv : ScalarVal)
    (hS : sv.signed = false) (hT : truncateBits sv.width sv.bits = sv.bits) :
    decodeScalar sv = Int.ofNat sv.bits.toNat := by
  unfold decodeScalar
  rw [hS, hT]; rfl

private theorem isAligned_add_mul8 (a : Allocation) (off idx : Nat)
    (hAlign : isAligned a off 3 = true) :
    isAligned a (off + idx * 8) 3 = true := by
  unfold isAligned at hAlign ⊢
  let ⟨hA, hM⟩ := bool_and_true_inv hAlign
  rw [hA]
  have hMod : off % 8 = 0 := eq_of_beq hM
  have hEq : (off + idx * 8) % 8 = 0 := by
    rw [Nat.add_mul_mod_self_right, hMod]
  exact beq_iff_eq.mpr hEq

private theorem isAligned_zero (a : Allocation) (off : Nat) :
    isAligned a off 0 = true := by
  unfold isAligned
  have hA : Nat.ble 0 a.alignLog2 = true := Nat.ble_eq_true_of_le (Nat.zero_le _)
  have hM : Nat.beq (Nat.mod off (Nat.pow 2 0)) 0 = true := beq_iff_eq.mpr (Nat.mod_one off)
  rw [hA, hM]; rfl

private theorem isInBounds_elem (a : Allocation) (off idx len elemSize : Nat)
    (hLt : idx < len)
    (hBnd : isInBounds a off (len * elemSize) = true) :
    isInBounds a (off + idx * elemSize) elemSize = true := by
  unfold isInBounds at hBnd ⊢
  have hLe : off + len * elemSize ≤ a.bytes.length := Nat.le_of_ble_eq_true hBnd
  have hStep : idx * elemSize + elemSize ≤ len * elemSize := by
    have h2 : (idx + 1) * elemSize ≤ len * elemSize := Nat.mul_le_mul_right elemSize hLt
    rw [Nat.succ_mul] at h2; exact h2
  have hTot : off + idx * elemSize + elemSize ≤ a.bytes.length := by
    rw [Nat.add_assoc]
    exact Nat.le_trans (Nat.add_le_add_left hStep off) hLe
  exact Nat.ble_eq_true_of_le hTot

private theorem storeWord_at_ok (w : IntWidth) (nBytes alignLog2 : Nat)
    (cm : CallerMemory) (aid : AllocId) (off : Nat) (a : Allocation) (sv : ScalarVal)
    (hLay : layoutOfTyV2 (.int w false) = some ⟨nBytes, alignLog2⟩)
    (hNz : Nat.beq nBytes 0 = false)
    (hLen : ((encodeUInt profileV2TargetEndian w.byteSize sv.bits.toNat).map
      (fun b => AllocByte.init b none)).length = nBytes)
    (hCheckV : checkValV2 (.scalar sv) (.int w false) = true)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hMut : a.mutability = .mut)
    (hBounds : isInBounds a off nBytes = true)
    (hAlign : isAligned a off alignLog2 = true) :
    ∃ m' : MemoryState,
      storeIndirectV2 (entryMemoryWithCaller cm) (.int w false)
        ⟨aid, off⟩ (.scalar sv) = .ok m' := by
  have hEnc : encodeValV2 profileV2TargetEndian (.int w false) (.scalar sv) =
      .ok ((encodeUInt profileV2TargetEndian w.byteSize sv.bits.toNat).map
        (fun b => AllocByte.init b none)) := by
    unfold encodeValV2
    rw [hCheckV, show (!true) = false from rfl, if_bool_false]
    dsimp only
    unfold encodeVal
    rw [show checkVal (.scalar sv) (.int w false) = true from hCheckV,
        show (!true) = false from rfl, if_bool_false]
  let bs := (encodeUInt profileV2TargetEndian w.byteSize sv.bits.toNat).map
    (fun b => AllocByte.init b none)
  let a' : Allocation :=
    { a with mutability := .mut, live := true, bytes := a.bytes.take off ++ bs ++ a.bytes.drop (off + nBytes) }
  let m' : MemoryState :=
    { nextAllocId := (entryMemoryWithCaller cm).nextAllocId
      allocations := replaceAllocation a' (entryMemoryWithCaller cm).allocations
      exposedAllocs := (entryMemoryWithCaller cm).exposedAllocs }
  refine ⟨m', ?_⟩
  unfold storeIndirectV2
  rw [hLay]; dsimp only
  rw [hEnc]; dsimp only
  unfold writeBytes
  rw [hLen]; dsimp only
  change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _
  rw [hFind]; dsimp only
  rw [hLive, hMut, hBounds, hAlign, hNz, if_bool_false,
      show (!true || !true || !true) = false from rfl, if_bool_false]

private theorem writePlaceDestV2_derefSlice_ok
    {locals : List LocalSlot} {cm : CallerMemory} {ty : MirTy}
    {aid : AllocId} {off : Nat} {a : Allocation} {v : Val} {m' : MemoryState}
    (hCheckV : checkValV2 v ty = true)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hStore : storeIndirectV2 (entryMemoryWithCaller cm) ty ⟨aid, off⟩ v = .ok m') :
    writePlaceDestV2 locals (entryMemoryWithCaller cm)
      (.derefSlice ty aid off) ty v = .ok (locals, m') := by
  unfold writePlaceDestV2
  rw [hCheckV]; dsimp only
  change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _
  rw [hFind]; dsimp only
  rw [hLive, show (!true) = false from rfl, if_bool_false, hStore]

private theorem writePlaceDestV2_deref_u64_ok
    {locals : List LocalSlot} {cm : CallerMemory} {pv : PtrVal}
    {aid : AllocId} {a : Allocation} {v : Val} {m' : MemoryState}
    (hCheckV : checkValV2 v (.int .i64 false) = true)
    (hAid : pv.allocId = some aid)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hMut : a.mutability = .mut)
    (hStore : storeIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
      ⟨aid, pv.offsetBytes.toNat⟩ v = .ok m') :
    writePlaceDestV2 locals (entryMemoryWithCaller cm)
      (.deref (.int .i64 false) ⟨8, 3⟩ pv) (.int .i64 false) v = .ok (locals, m') := by
  unfold writePlaceDestV2
  rw [hCheckV]; dsimp only
  rw [hAid]
  change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _
  rw [hFind]; dsimp only
  rw [hLive, hMut,
      show (Nat.blt 0 8 && (!true || !Mutability.mut.beq Mutability.mut)) = false from rfl,
      if_bool_false, hStore]

private theorem refValidInMem_mut_slice_int (m : MemoryState) (w : IntWidth) (pv : PtrVal) (len : UInt64)
    (h : refValidInMem m .mut (.slice (.int w false)) (.slicePtr pv len) = .ok ()) :
    ∃ v, sliceFromRawPartsCheck m true (intLayout w).size (intLayout w).alignLog2 pv len = .ok v := by
  unfold refValidInMem at h
  dsimp only at h
  rw [show (!isSizedNoRefV2Ty (.int w false) && !isOwnedDataTyV2 (.int w false)) = false from by cases w <;> rfl] at h
  rw [if_bool_false] at h
  rw [show layoutOfTyV2 (.int w false) = some (intLayout w) from rfl] at h
  dsimp only at h
  rw [show Mutability.beq .mut .mut = true from rfl] at h
  cases hSC : sliceFromRawPartsCheck m true (intLayout w).size (intLayout w).alignLog2 pv len with
  | error k => rw [hSC] at h; cases h
  | ok v => exact ⟨v, rfl⟩

/-- Invert `sliceFromRawPartsCheck` for a non-empty mutable integer slice (`isMut = true`). -/
private theorem sliceFromRawPartsCheck_mut_nonempty_inv
    (cm : CallerMemory) (elemSize elemAlignLog2 : Nat) (pv : PtrVal) (len : UInt64)
    (hElemPos : 0 < elemSize)
    (hLenPos : 0 < len.toNat)
    (hCheck : sliceFromRawPartsCheck (entryMemoryWithCaller cm) true elemSize elemAlignLog2 pv len =
      .ok (.slicePtr pv len)) :
    ∃ (aid : AllocId) (a : Allocation),
      pv.allocId = some aid ∧
      findAllocation aid cm.allocations = some a ∧
      a.live = true ∧
      a.mutability = .mut ∧
      isInBounds a pv.offsetBytes.toNat (len.toNat * elemSize) = true ∧
      isAligned a pv.offsetBytes.toNat elemAlignLog2 = true := by
  have hTotPos : 0 < len.toNat * elemSize := Nat.mul_pos hLenPos hElemPos
  have hTotBl : Nat.blt 0 (len.toNat * elemSize) = true := nat_blt_of_lt hTotPos
  unfold sliceFromRawPartsCheck at hCheck
  dsimp only at hCheck
  cases hRaw : sliceRefRawCheck (entryMemoryWithCaller cm) true elemSize elemAlignLog2 pv len with
  | error k => rw [hRaw] at hCheck; cases hCheck
  | ok optA =>
    rw [hRaw] at hCheck
    unfold sliceRefRawCheck at hRaw
    dsimp only at hRaw
    cases hAid : pv.allocId with
    | none =>
      rw [hAid] at hRaw
      cases hMax : Nat.blt (len.toNat * elemSize) isizeMaxBytes with
      | false => rw [hMax] at hRaw; cases hRaw
      | true =>
        rw [hMax, hTotBl] at hRaw
        cases hNull : Nat.beq pv.offsetBytes.toNat 0 <;> rw [hNull] at hRaw <;> cases hRaw
    | some aid =>
      rw [hAid] at hRaw
      cases hMax : Nat.blt (len.toNat * elemSize) isizeMaxBytes with
      | false => rw [hMax] at hRaw; cases hRaw
      | true =>
        rw [hMax] at hRaw; dsimp only at hRaw
        cases hFind : findAllocation aid cm.allocations with
        | none =>
          change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _ at hRaw
          rw [hFind] at hRaw; cases hRaw
        | some a =>
          change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _ at hRaw
          rw [hFind] at hRaw; dsimp only at hRaw
          cases hLive : a.live with
          | false => rw [hLive] at hRaw; cases hRaw
          | true =>
            cases hBnd : isInBounds a pv.offsetBytes.toNat (len.toNat * elemSize) with
            | false => rw [hLive, hBnd] at hRaw; cases hRaw
            | true =>
              cases hAln : isAligned a pv.offsetBytes.toNat elemAlignLog2 with
              | false => rw [hLive, hBnd, hAln] at hRaw; cases hRaw
              | true =>
                rw [hLive, hBnd, hAln, hTotBl] at hRaw
                cases hMut : a.mutability with
                | shared => rw [hMut] at hRaw; cases hRaw
                | «mut» => exact ⟨aid, a, rfl, hFind, hLive, hMut, hBnd, hAln⟩

private theorem entryMemoryForArgsV2_mutSlice_eq (cm : CallerMemory) (body : Body)
    (w : IntWidth) (pv : PtrVal) (len : UInt64) (idxSv valSv : ScalarVal)
    (hRef : refValidInMem (entryMemoryWithCaller cm) .mut (.slice (.int w false)) (.slicePtr pv len) = .ok ()) :
    entryMemoryForArgsV2 cm ((body.locals.drop 1).take body.argumentCount)
      [.slicePtr pv len, .scalar idxSv, .scalar valSv] = entryMemoryWithCaller cm := by
  apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
  dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
  cases hAid : pv.allocId with
  | none =>
    dsimp only [Option.getD, entryMemoryWithCaller]
    rw [nat_max_zero 0, nat_max_zero 0, nat_max_zero 0]
    exact Nat.le_trans (Nat.succ_le_succ (Nat.zero_le _)) (nat_le_max_right _ _)
  | some aid =>
    dsimp only [Option.getD]
    rw [nat_max_zero 0, nat_max_zero 0, nat_max_zero aid]
    let ⟨_, hSC⟩ := refValidInMem_mut_slice_int (entryMemoryWithCaller cm) w pv len hRef
    unfold sliceFromRawPartsCheck at hSC
    cases hSR : sliceRefRawCheck (entryMemoryWithCaller cm) true
        (intLayout w).size (intLayout w).alignLog2 pv len with
    | error k => rw [hSR] at hSC; cases hSC
    | ok _ =>
      unfold sliceRefRawCheck at hSR
      dsimp only at hSR
      rw [hAid] at hSR
      cases hMax : Nat.blt (len.toNat * (intLayout w).size) isizeMaxBytes with
      | false => rw [hMax] at hSR; cases hSR
      | true =>
        rw [hMax] at hSR; dsimp only at hSR
        cases hFind : findAllocation aid cm.allocations with
        | none =>
          change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _ at hSR
          rw [hFind] at hSR; cases hSR
        | some a =>
          exact entryMemoryWithCaller_nextAllocId_ge_succ hFind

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
    change Nat.pow (Nat.pow 2 8) 8 = Nat.pow 2 (8 * 8)
    exact (Nat.pow_mul 2 8 8).symm
  rw [hEq] at hLt
  exact hLt

private theorem loadU64_at_ok (cm : CallerMemory) (aid : AllocId) (off : Nat)
    (a : Allocation)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hBounds : isInBounds a off 8 = true)
    (hAlign : isAligned a off 3 = true)
    (hInit : isSliceAllInit ((a.bytes.drop off).take 8) = true) :
    ∃ sv : ScalarVal,
      loadIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
        ⟨aid, off⟩ = .ok (some (.scalar sv)) ∧
      checkValV2 (.scalar sv) (.int .i64 false) = true := by
  unfold loadIndirectV2
  rw [show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
  dsimp only
  rw [readBytes_ok_of_alloc (m := entryMemoryWithCaller cm) hFind hLive hBounds hAlign]
  have hLe : off + 8 ≤ a.bytes.length := Nat.le_of_ble_eq_true hBounds
  have hTakeLen := list_drop_take_len off 8 a.bytes hLe
  match isSliceAllInit_take_eight _ hTakeLen hInit with
  | ⟨b0, b1, b2, b3, b4, b5, b6, b7, p0, p1, p2, p3, p4, p5, p6, p7, hEq⟩ =>
    rw [hEq]
    have hTrunc := truncateBits_i64_ofNat_lt (decodeUInt_little_eight_lt b0 b1 b2 b3 b4 b5 b6 b7)
    have hBne : (truncateBits .i64 (BitVec.ofNat 128 (decodeUInt .little [b0, b1, b2, b3, b4, b5, b6, b7])) !=
        BitVec.ofNat 128 (decodeUInt .little [b0, b1, b2, b3, b4, b5, b6, b7])) = false := by
      rw [hTrunc]; exact bne_self_eq_false _
    have hDec : decodeValV2 profileV2TargetEndian (.int .i64 false)
        [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
         .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7] =
        .ok (some (.scalar ⟨.i64, false,
          truncateBits .i64 (BitVec.ofNat 128 (decodeUInt .little [b0, b1, b2, b3, b4, b5, b6, b7]))⟩)) := by
      unfold decodeValV2 decodeVal
      rw [show layoutOfTy (.int .i64 false) = some ⟨8, 3⟩ from rfl]
      dsimp only [initBytes?, profileV2TargetEndian, evalConstLit]
      rw [show (![AllocByte.init b0 p0, AllocByte.init b1 p1, AllocByte.init b2 p2, AllocByte.init b3 p3,
          AllocByte.init b4 p4, AllocByte.init b5 p5, AllocByte.init b6 p6, AllocByte.init b7 p7].length.beq 8) = false from rfl,
          if_bool_false,
          show Nat.beq 8 0 = false from rfl, if_bool_false,
          hBne, if_bool_false]
    exact ⟨_, hDec, checkValV2_scalar_of_trunc .i64 false _ (truncateBits_idem .i64 _)⟩

-- ============================================================================
-- Body 0: `bitpacked_write_word_checked(words: &mut [u64], idx: usize, val: u64) -> bool`
-- ============================================================================

private theorem body0_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_0 q) :
    WellFormedV2 (entryProgForBody Captured.program 0) q ∧
    match q.args with
    | [.slicePtr pv len, .scalar idxSv, .scalar valSv] =>
      if Nat.blt idxSv.bits.toNat len.toNat then
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ m' : MemoryState,
            storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ (.scalar valSv) = .ok m' ∧
            BehaviorV2 (entryProgForBody Captured.program 0) q
              (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
      else
        BehaviorV2 (entryProgForBody Captured.program 0) q
          (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, v2, hArgsEq, hChk0, hChk1, hChk2⟩ := checkArgsMatchV2_triple_inv hArgsMatch
    let ⟨pv, len, hV0, hPvW⟩ := checkValV2_ref_slice_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    let ⟨valSv, hV2, hValW, hValS, hValT⟩ := checkValV2_int_inv hChk2
    subst hArgsEq hV0 hV1 hV2
    have hRefMut : refValidInMem (entryMemoryWithCaller cm) .mut
        (.slice (.int .i64 false)) (.slicePtr pv len) = .ok () := by
      change refsValidInMemList (entryMemoryWithCaller cm)
        [.ref .mut (.slice (.int .i64 false)), .int .isize false, .int .i64 false]
        [.slicePtr pv len, .scalar idxSv, .scalar valSv] = true at hRefs
      dsimp only [refsValidInMemList, refsValidInMem] at hRefs
      cases hR : refValidInMem (entryMemoryWithCaller cm) .mut
          (.slice (.int .i64 false)) (.slicePtr pv len) with
      | error k => rw [hR] at hRefs; cases hRefs
      | ok u => cases u; rfl
    have hRefSh : refValidInMem (entryMemoryWithCaller cm) .shared
        (.slice (.int .i64 false)) (.slicePtr pv len) = .ok () :=
      refValid_shared_of_mut hRefMut
    have hEntryEq := entryMemoryForArgsV2_mutSlice_eq cm Captured.body_0 .i64 pv len idxSv valSv hRefMut
    let p0 := entryProgForBody Captured.program 0
    let m0 := entryMemoryWithCaller cm
    let lenBits := truncateBits .isize (BitVec.ofNat 128 len.toNat)
    let lenSv : ScalarVal := ⟨.isize, false, lenBits⟩
    have hLenBitsEq : lenBits = BitVec.ofNat 128 len.toNat := by
      apply truncateBits_of_toNat_lt
      have hU64 : len.toNat < Nat.pow 2 64 := len.toBitVec.isLt
      have h128 : Nat.pow 2 64 < Nat.pow 2 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      have hMod : (BitVec.ofNat 128 len.toNat).toNat = len.toNat :=
        Nat.mod_eq_of_lt (Nat.lt_trans hU64 h128)
      rw [hMod]; exact hU64
    have hChkLen : checkValV2 (.scalar lenSv) (.int .isize false) = true :=
      checkValV2_scalar_of_trunc .isize false lenBits (truncateBits_idem .isize _)
    have hChkSh : checkValV2 (.slicePtr pv len) (.ref .shared (.slice (.int .i64 false))) = true := by
      unfold checkValV2; rw [hPvW]; rfl
    have hChkRaw : checkValV2 (.slicePtr pv len) (.rawPtr .shared (.slice (.int .i64 false))) = true := by
      unfold checkValV2; rw [hPvW]; rfl
    have hDecIdx : decodeScalar idxSv = Int.ofNat idxSv.bits.toNat := by
      apply decodeScalar_unsigned idxSv hIdxS; rw [hIdxW]; exact hIdxT
    have hDecLen : decodeScalar lenSv = Int.ofNat len.toNat := by
      have h1 := decodeScalar_unsigned lenSv rfl (truncateBits_idem .isize _)
      rw [h1]
      have hU64 : len.toNat < Nat.pow 2 64 := len.toBitVec.isLt
      have h128 : Nat.pow 2 64 < Nat.pow 2 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      have hToNat : lenBits.toNat = len.toNat := by
        rw [hLenBitsEq]; exact Nat.mod_eq_of_lt (Nat.lt_trans hU64 h128)
      exact congrArg Int.ofNat hToNat
    have hEvalLt : evalBinOp .lt (.scalar idxSv) (.scalar lenSv) =
        .ok (.bool (Nat.blt idxSv.bits.toNat len.toNat)) := by
      unfold evalBinOp; dsimp only
      rw [show BinOp.lt.isShift = false from rfl, if_bool_false,
          hIdxW, hIdxS,
          show (!(IntWidth.beq .isize .isize && (false == false))) = false from rfl,
          if_bool_false, hDecIdx, hDecLen, decide_int_ofNat_lt]
    let cmpB := Nat.blt idxSv.bits.toNat len.toNat
    let s1 : LocalSlot := .immediate (some (.slicePtr pv len))
    let s2 : LocalSlot := .immediate (some (.scalar idxSv))
    let s3 : LocalSlot := .immediate (some (.scalar valSv))
    let n : LocalSlot := .immediate none
    let l0  : List LocalSlot := [n, s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, n, n]
    let l1  : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
    let l2  : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
    let l3  : List LocalSlot := [n, s1, s2, s3, n, s2, .dead, .dead, .dead, .dead, n, n, n]
    let l4  : List LocalSlot := [n, s1, s2, s3, n, s2, n, .dead, .dead, .dead, n, n, n]
    let l5  : List LocalSlot := [n, s1, s2, s3, n, s2, n, n, .dead, .dead, n, n, n]
    let l6  : List LocalSlot := [n, s1, s2, s3, n, s2, n, s1, .dead, .dead, n, n, n]
    let l7  : List LocalSlot := [n, s1, s2, s3, n, s2, .immediate (some (.scalar lenSv)), n, .dead, .dead, n, n, n]
    let l8  : List LocalSlot := [n, s1, s2, s3, n, s2, .immediate (some (.scalar lenSv)), .dead, .dead, .dead, n, n, n]
    let l8m : List LocalSlot := [n, s1, s2, s3, n, n, .immediate (some (.scalar lenSv)), .dead, .dead, .dead, n, n, n]
    let l8' : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
    let l9  : List LocalSlot := [n, s1, s2, s3, .immediate (some (.bool cmpB)), n, n, .dead, .dead, .dead, n, n, n]
    have hStep0 : initStateV2 p0 ⟨[.slicePtr pv len, .scalar idxSv, .scalar valSv], cm⟩ =
        .ok (stateV2 (frameV2 0 0 0 l0) cm m0) := by
      dsimp only [m0]; rw [← hEntryEq]
      exact initStateV2_ok_of (p := p0) (q := ⟨[.slicePtr pv len, .scalar idxSv, .scalar valSv], cm⟩)
        (body := Captured.body_0)
        rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
        hArgsMatch hRefs hDisj
    have hStep1 : evalStepV2 p0 (stateV2 (frameV2 0 0 0 l0) cm m0) =
        .step (stateV2 (frameV2 0 0 1 l1) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep2 : evalStepV2 p0 (stateV2 (frameV2 0 0 1 l1) cm m0) =
        .step (stateV2 (frameV2 0 0 2 l2) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep3 : evalStepV2 p0 (stateV2 (frameV2 0 0 2 l2) cm m0) =
        .step (stateV2 (frameV2 0 0 3 l3) cm m0) :=
      evalStepV2_assign_local rfl rfl rfl rfl rfl
        (writePlaceDestV2_immediate_ok (locals := l2) hChk1 rfl rfl)
    have hStep4 : evalStepV2 p0 (stateV2 (frameV2 0 0 3 l3) cm m0) =
        .step (stateV2 (frameV2 0 0 4 l4) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep5 : evalStepV2 p0 (stateV2 (frameV2 0 0 4 l4) cm m0) =
        .step (stateV2 (frameV2 0 0 5 l5) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep6 : evalStepV2 p0 (stateV2 (frameV2 0 0 5 l5) cm m0) =
        .step (stateV2 (frameV2 0 0 6 l6) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l5) hChkSh rfl rfl)
      exact evalRvalueV2_ref_deref_ok rfl rfl rfl hRefSh
    have hStep7 : evalStepV2 p0 (stateV2 (frameV2 0 0 6 l6) cm m0) =
        .step (stateV2 (frameV2 0 1 0 l7) cm m0) := by
      refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .scalar lenSv)
        rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
      · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
          execCoreCallWithMemOutcome execCoreCallOp
        dsimp only
        rw [show (!(MirTy.int .isize false).beq (.int .isize false)) = false from rfl,
            if_bool_false, hRefSh]
      · unfold writePlaceV2
        dsimp only [resolvePlaceDestV2]
        exact writePlaceDestV2_immediate_ok (locals := _) hChkLen rfl rfl
    have hStep8 : evalStepV2 p0 (stateV2 (frameV2 0 1 0 l7) cm m0) =
        .step (stateV2 (frameV2 0 1 1 l8) cm m0) :=
      evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
    have hStep9 : evalStepV2 p0 (stateV2 (frameV2 0 1 1 l8) cm m0) =
        .step (stateV2 (frameV2 0 1 2 l9) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l8') rfl rfl rfl)
      unfold evalRvalueV2; dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_0.locals l8 m0 (.move ⟨5, []⟩) = .ok (.scalar idxSv, l8m, m0) from rfl]
      dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_0.locals l8m m0 (.move ⟨6, []⟩) = .ok (.scalar lenSv, l8', m0) from rfl]
      dsimp only
      rw [hEvalLt]
    cases hCmp : Nat.blt idxSv.bits.toNat len.toNat with
    | false =>
      let l10 : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
      let l11 : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
      let l12 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l13 : List LocalSlot := [.immediate (some (.bool false)), s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l14 : List LocalSlot := [.immediate (some (.bool false)), s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, n, n]
      have hStep10 : evalStepV2 p0 (stateV2 (frameV2 0 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 0 4 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p0 (stateV2 (frameV2 0 4 0 l10) cm m0) =
          .step (stateV2 (frameV2 0 4 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p0 (stateV2 (frameV2 0 4 1 l11) cm m0) =
          .step (stateV2 (frameV2 0 4 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p0 (stateV2 (frameV2 0 4 2 l12) cm m0) =
          .step (stateV2 (frameV2 0 4 3 l13) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l12) rfl rfl rfl)
      have hStep14 : evalStepV2 p0 (stateV2 (frameV2 0 4 3 l13) cm m0) =
          .step (stateV2 (frameV2 0 5 0 l13) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep15 : evalStepV2 p0 (stateV2 (frameV2 0 5 0 l13) cm m0) =
          .step (stateV2 (frameV2 0 5 1 l14) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p0 (stateV2 (frameV2 0 5 1 l14) cm m0) =
          .done (.returned ⟨.bool false, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.bool false, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_done hStep16 rfl))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; exact hRes.2
    | true =>
      have hIdxLt : idxSv.bits.toNat < len.toNat := nat_lt_of_blt hCmp
      have hLenPos : 0 < len.toNat := Nat.lt_of_le_of_lt (Nat.zero_le _) hIdxLt
      have hSliceChk : sliceFromRawPartsCheck m0 true 8 3 pv len = .ok (.slicePtr pv len) := by
        let ⟨_, hSC⟩ := refValidInMem_mut_slice_int m0 .i64 pv len hRefMut
        dsimp only [intLayout] at hSC
        have hEq := hSC
        unfold sliceFromRawPartsCheck at hEq
        cases hSR : sliceRefRawCheck m0 true 8 3 pv len with
        | error k => rw [hSR] at hEq; cases hEq
        | ok optA =>
          rw [hSR] at hEq
          cases optA with
          | none => cases hEq; exact hSC
          | some a =>
            dsimp only at hEq
            cases hI : isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take (len.toNat * 8)) with
            | false => rw [hI] at hEq; cases hEq
            | true => rw [hI] at hEq; cases hEq; exact hSC
      let ⟨aid, a, hAid, hFind, hLive, hMut, hBndAll, hAlnBase⟩ :=
        sliceFromRawPartsCheck_mut_nonempty_inv cm 8 3 pv len (by decide) hLenPos hSliceChk
      have hElemBnd : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 8 = true :=
        isInBounds_elem a pv.offsetBytes.toNat idxSv.bits.toNat len.toNat 8 hIdxLt hBndAll
      have hElemAln : isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 3 = true :=
        isAligned_add_mul8 a pv.offsetBytes.toNat idxSv.bits.toNat hAlnBase
      let ⟨m', hStore⟩ := storeWord_at_ok .i64 8 3 cm aid (pv.offsetBytes.toNat + idxSv.bits.toNat * 8)
        a valSv rfl rfl rfl hChk2 hFind hLive hMut hElemBnd hElemAln
      let l10 : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
      let l11 : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
      let l12 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l13 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, n, .dead, n, n, n]
      let l14 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, .dead, n, n, n]
      let l15 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, n, n, n, n]
      let l16 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, n, n]
      let l17 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, s1, n, n]
      let l18 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), n]
      let l19 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), .immediate (some (.bool true))]
      let l20 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), n]
      let l21 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, n, s2, n, .immediate (some (.scalar lenSv)), n]
      let l22 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, s2, n, .immediate (some (.scalar lenSv)), n]
      let l23 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      let l24 : List LocalSlot := [.immediate (some (.bool true)), s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      let l25 : List LocalSlot := [.immediate (some (.bool true)), s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      have hStep10 : evalStepV2 p0 (stateV2 (frameV2 0 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 0 2 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p0 (stateV2 (frameV2 0 2 0 l10) cm m0) =
          .step (stateV2 (frameV2 0 2 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p0 (stateV2 (frameV2 0 2 1 l11) cm m0) =
          .step (stateV2 (frameV2 0 2 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p0 (stateV2 (frameV2 0 2 2 l12) cm m0) =
          .step (stateV2 (frameV2 0 2 3 l13) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p0 (stateV2 (frameV2 0 2 3 l13) cm m0) =
          .step (stateV2 (frameV2 0 2 4 l14) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) hChk2 rfl rfl)
      have hStep15 : evalStepV2 p0 (stateV2 (frameV2 0 2 4 l14) cm m0) =
          .step (stateV2 (frameV2 0 2 5 l15) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p0 (stateV2 (frameV2 0 2 5 l15) cm m0) =
          .step (stateV2 (frameV2 0 2 6 l16) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l15) hChk1 rfl rfl)
      have hStep17 : evalStepV2 p0 (stateV2 (frameV2 0 2 6 l16) cm m0) =
          .step (stateV2 (frameV2 0 2 7 l17) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l16) hChkRaw rfl rfl)
        unfold evalRvalueV2 evalFakeAddressOfRvalueV2; dsimp only
        rw [show Trusted.MirSemantics.getElem? Captured.body_0.locals 1 =
              some (.ref .mut (.slice (.int .i64 false))) from rfl,
            show Trusted.MirSemantics.getElem? l16 1 = some s1 from rfl]
        dsimp only [s1]
        rw [show (isOverflowPairTy (.slice (.int .i64 false)) ||
              !MirTy.beq (.rawPtr .shared (.slice (.int .i64 false)))
                (.rawPtr .shared (.slice (.int .i64 false)))) = false from rfl,
            if_bool_false]
        unfold refValidInMemWithVTables; dsimp only; rw [hRefMut]
      have hStep18 : evalStepV2 p0 (stateV2 (frameV2 0 2 7 l17) cm m0) =
          .step (stateV2 (frameV2 0 2 8 l18) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l16) hChkLen rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalOperandToSlotV2 Captured.body_0.locals l17 m0 (.move ⟨10, []⟩) =
              .ok (.rawPtr .shared (.slice (.int .i64 false)), some (.slicePtr pv len), l16, m0) from rfl]
        dsimp only [lenSv]
        rw [show (!(MirTy.int IntWidth.isize false).beq (MirTy.int IntWidth.isize false)) = false from rfl,
            if_bool_false]
      have hStep19 : evalStepV2 p0 (stateV2 (frameV2 0 2 8 l18) cm m0) =
          .step (stateV2 (frameV2 0 2 9 l19) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l18) rfl rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_0.locals l18 m0 (.copy ⟨9, []⟩) = .ok (.scalar idxSv, l18, m0) from rfl]
        dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_0.locals l18 m0 (.copy ⟨11, []⟩) = .ok (.scalar lenSv, l18, m0) from rfl]
        dsimp only
        rw [hEvalLt, hCmp]
      have hStep20 : evalStepV2 p0 (stateV2 (frameV2 0 2 9 l19) cm m0) =
          .step (stateV2 (frameV2 0 3 0 l20) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        rfl
      have hResolveDest : resolvePlaceDestV2 Captured.body_0.locals l20 m0
          ⟨1, [.deref, .index 9]⟩ (.int .i64 false) =
          .ok (.derefSlice (.int .i64 false) aid (pv.offsetBytes.toNat + idxSv.bits.toNat * 8)) := by
        unfold resolvePlaceDestV2; dsimp only
        unfold resolveIndexProjsV2
        unfold resolveIndexProjsV2 readIndexLocalV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_0.locals 9 = some (.int .isize false) from rfl,
            show Trusted.MirSemantics.getElem? l20 9 = some s2 from rfl]
        dsimp only [s2]
        rw [hIdxW, hIdxS, show (IntWidth.isize.beq .isize && !false) = true from rfl, if_bool_true]
        dsimp only [consResolvedProjV2, resolveIndexProjsV2]
        rw [show Trusted.MirSemantics.getElem? Captured.body_0.locals 1 =
              some (.ref .mut (.slice (.int .i64 false))) from rfl,
            show Trusted.MirSemantics.getElem? l20 1 = some s1 from rfl]
        dsimp only [s1]
        rw [show isUnsizedTy (.slice (.int .i64 false)) = true from rfl, if_bool_true,
            show (!Mutability.beq .mut .mut) = false from rfl, if_bool_false]
        unfold sliceElemAddrV2 constantIndexOffset
        rw [show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
        dsimp only
        have hIdxLe : Nat.ble (idxSv.bits.toNat + 1) len.toNat = true := Nat.ble_eq_true_of_le hIdxLt
        rw [hIdxLe, show (!true) = false from rfl, if_bool_false,
            if_bool_false, hCmp, show (!true) = false from rfl, if_bool_false]
        dsimp only [projectMemoryLayoutV2]
        rw [hAid]; dsimp only
        rw [show findAllocation aid m0.allocations = some a from hFind]; dsimp only
        rw [hLive, hElemBnd, hElemAln, show (!true || !true || !true) = false from rfl, if_bool_false]
        dsimp only
        rw [Nat.add_zero, show (!MirTy.beq (.int .i64 false) (.int .i64 false)) = false from rfl, if_bool_false]
      have hStep21 : evalStepV2 p0 (stateV2 (frameV2 0 3 0 l20) cm m0) =
          .step (stateV2 (frameV2 0 3 1 l21) cm m') := by
        refine (evalStepV2_stmt rfl rfl rfl).trans ?_
        unfold evalStatementV2; dsimp only
        rw [show placeStaticTyV2 Captured.body_0.locals ⟨1, [.deref, .index 9]⟩ = some (.int .i64 false) from rfl]
        dsimp only
        rw [hResolveDest]; dsimp only
        rw [show evalRvalueV2 Captured.body_0.locals l20 m0 (.int .i64 false)
              (.use (.move ⟨8, []⟩)) Captured.body_0.vtables = .ok (.scalar valSv, l21, m0) from rfl]
        dsimp only
        rw [writePlaceDestV2_derefSlice_ok hChk2 hFind hLive hStore]
        dsimp only; rfl
      have hStep22 : evalStepV2 p0 (stateV2 (frameV2 0 3 1 l21) cm m') =
          .step (stateV2 (frameV2 0 3 2 l22) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep23 : evalStepV2 p0 (stateV2 (frameV2 0 3 2 l22) cm m') =
          .step (stateV2 (frameV2 0 3 3 l23) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep24 : evalStepV2 p0 (stateV2 (frameV2 0 3 3 l23) cm m') =
          .step (stateV2 (frameV2 0 3 4 l24) cm m') :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l23) rfl rfl rfl)
      have hStep25 : evalStepV2 p0 (stateV2 (frameV2 0 3 4 l24) cm m') =
          .step (stateV2 (frameV2 0 5 0 l24) cm m') :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep26 : evalStepV2 p0 (stateV2 (frameV2 0 5 0 l24) cm m') =
          .step (stateV2 (frameV2 0 5 1 l25) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep27 : evalStepV2 p0 (stateV2 (frameV2 0 5 1 l25) cm m') =
          .done (.returned ⟨.bool true, extractReturnMemoryV2 cm m' []⟩) := rfl
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_step hStep16 (runsV2_step hStep17 (runsV2_step hStep18
                    (runsV2_step hStep19 (runsV2_step hStep20 (runsV2_step hStep21
                      (runsV2_step hStep22 (runsV2_step hStep23 (runsV2_step hStep24
                        (runsV2_step hStep25 (runsV2_step hStep26 (runsV2_done hStep27 rfl)))))))))))))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp, hAid]
      exact ⟨m', hStore, hRes.2⟩

-- ============================================================================
-- Body 1: `fp8_write_byte_checked(bytes: &mut [u8], idx: usize, val: u8) -> bool`
-- ============================================================================

private theorem body1_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_1 q) :
    WellFormedV2 (entryProgForBody Captured.program 1) q ∧
    match q.args with
    | [.slicePtr pv len, .scalar idxSv, .scalar valSv] =>
      if Nat.blt idxSv.bits.toNat len.toNat then
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ m' : MemoryState,
            storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i8 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat⟩ (.scalar valSv) = .ok m' ∧
            BehaviorV2 (entryProgForBody Captured.program 1) q
              (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
      else
        BehaviorV2 (entryProgForBody Captured.program 1) q
          (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, v2, hArgsEq, hChk0, hChk1, hChk2⟩ := checkArgsMatchV2_triple_inv hArgsMatch
    let ⟨pv, len, hV0, hPvW⟩ := checkValV2_ref_slice_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    let ⟨valSv, hV2, hValW, hValS, hValT⟩ := checkValV2_int_inv hChk2
    subst hArgsEq hV0 hV1 hV2
    have hRefMut : refValidInMem (entryMemoryWithCaller cm) .mut
        (.slice (.int .i8 false)) (.slicePtr pv len) = .ok () := by
      change refsValidInMemList (entryMemoryWithCaller cm)
        [.ref .mut (.slice (.int .i8 false)), .int .isize false, .int .i8 false]
        [.slicePtr pv len, .scalar idxSv, .scalar valSv] = true at hRefs
      dsimp only [refsValidInMemList, refsValidInMem] at hRefs
      cases hR : refValidInMem (entryMemoryWithCaller cm) .mut
          (.slice (.int .i8 false)) (.slicePtr pv len) with
      | error k => rw [hR] at hRefs; cases hRefs
      | ok u => cases u; rfl
    have hRefSh : refValidInMem (entryMemoryWithCaller cm) .shared
        (.slice (.int .i8 false)) (.slicePtr pv len) = .ok () :=
      refValid_shared_of_mut hRefMut
    have hEntryEq := entryMemoryForArgsV2_mutSlice_eq cm Captured.body_1 .i8 pv len idxSv valSv hRefMut
    let p1 := entryProgForBody Captured.program 1
    let m0 := entryMemoryWithCaller cm
    let lenBits := truncateBits .isize (BitVec.ofNat 128 len.toNat)
    let lenSv : ScalarVal := ⟨.isize, false, lenBits⟩
    have hLenBitsEq : lenBits = BitVec.ofNat 128 len.toNat := by
      apply truncateBits_of_toNat_lt
      have hU64 : len.toNat < Nat.pow 2 64 := len.toBitVec.isLt
      have h128 : Nat.pow 2 64 < Nat.pow 2 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      have hMod : (BitVec.ofNat 128 len.toNat).toNat = len.toNat :=
        Nat.mod_eq_of_lt (Nat.lt_trans hU64 h128)
      rw [hMod]; exact hU64
    have hChkLen : checkValV2 (.scalar lenSv) (.int .isize false) = true :=
      checkValV2_scalar_of_trunc .isize false lenBits (truncateBits_idem .isize _)
    have hChkSh : checkValV2 (.slicePtr pv len) (.ref .shared (.slice (.int .i8 false))) = true := by
      unfold checkValV2; rw [hPvW]; rfl
    have hChkRaw : checkValV2 (.slicePtr pv len) (.rawPtr .shared (.slice (.int .i8 false))) = true := by
      unfold checkValV2; rw [hPvW]; rfl
    have hDecIdx : decodeScalar idxSv = Int.ofNat idxSv.bits.toNat := by
      apply decodeScalar_unsigned idxSv hIdxS; rw [hIdxW]; exact hIdxT
    have hDecLen : decodeScalar lenSv = Int.ofNat len.toNat := by
      have h1 := decodeScalar_unsigned lenSv rfl (truncateBits_idem .isize _)
      rw [h1]
      have hU64 : len.toNat < Nat.pow 2 64 := len.toBitVec.isLt
      have h128 : Nat.pow 2 64 < Nat.pow 2 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      have hToNat : lenBits.toNat = len.toNat := by
        rw [hLenBitsEq]; exact Nat.mod_eq_of_lt (Nat.lt_trans hU64 h128)
      exact congrArg Int.ofNat hToNat
    have hEvalLt : evalBinOp .lt (.scalar idxSv) (.scalar lenSv) =
        .ok (.bool (Nat.blt idxSv.bits.toNat len.toNat)) := by
      unfold evalBinOp; dsimp only
      rw [show BinOp.lt.isShift = false from rfl, if_bool_false,
          hIdxW, hIdxS,
          show (!(IntWidth.beq .isize .isize && (false == false))) = false from rfl,
          if_bool_false, hDecIdx, hDecLen, decide_int_ofNat_lt]
    let cmpB := Nat.blt idxSv.bits.toNat len.toNat
    let s1 : LocalSlot := .immediate (some (.slicePtr pv len))
    let s2 : LocalSlot := .immediate (some (.scalar idxSv))
    let s3 : LocalSlot := .immediate (some (.scalar valSv))
    let n : LocalSlot := .immediate none
    let l0  : List LocalSlot := [n, s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, n, n]
    let l1  : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
    let l2  : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
    let l3  : List LocalSlot := [n, s1, s2, s3, n, s2, .dead, .dead, .dead, .dead, n, n, n]
    let l4  : List LocalSlot := [n, s1, s2, s3, n, s2, n, .dead, .dead, .dead, n, n, n]
    let l5  : List LocalSlot := [n, s1, s2, s3, n, s2, n, n, .dead, .dead, n, n, n]
    let l6  : List LocalSlot := [n, s1, s2, s3, n, s2, n, s1, .dead, .dead, n, n, n]
    let l7  : List LocalSlot := [n, s1, s2, s3, n, s2, .immediate (some (.scalar lenSv)), n, .dead, .dead, n, n, n]
    let l8  : List LocalSlot := [n, s1, s2, s3, n, s2, .immediate (some (.scalar lenSv)), .dead, .dead, .dead, n, n, n]
    let l8m : List LocalSlot := [n, s1, s2, s3, n, n, .immediate (some (.scalar lenSv)), .dead, .dead, .dead, n, n, n]
    let l8' : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
    let l9  : List LocalSlot := [n, s1, s2, s3, .immediate (some (.bool cmpB)), n, n, .dead, .dead, .dead, n, n, n]
    have hStep0 : initStateV2 p1 ⟨[.slicePtr pv len, .scalar idxSv, .scalar valSv], cm⟩ =
        .ok (stateV2 (frameV2 1 0 0 l0) cm m0) := by
      dsimp only [m0]; rw [← hEntryEq]
      exact initStateV2_ok_of (p := p1) (q := ⟨[.slicePtr pv len, .scalar idxSv, .scalar valSv], cm⟩)
        (body := Captured.body_1)
        rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
        hArgsMatch hRefs hDisj
    have hStep1 : evalStepV2 p1 (stateV2 (frameV2 1 0 0 l0) cm m0) =
        .step (stateV2 (frameV2 1 0 1 l1) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep2 : evalStepV2 p1 (stateV2 (frameV2 1 0 1 l1) cm m0) =
        .step (stateV2 (frameV2 1 0 2 l2) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep3 : evalStepV2 p1 (stateV2 (frameV2 1 0 2 l2) cm m0) =
        .step (stateV2 (frameV2 1 0 3 l3) cm m0) :=
      evalStepV2_assign_local rfl rfl rfl rfl rfl
        (writePlaceDestV2_immediate_ok (locals := l2) hChk1 rfl rfl)
    have hStep4 : evalStepV2 p1 (stateV2 (frameV2 1 0 3 l3) cm m0) =
        .step (stateV2 (frameV2 1 0 4 l4) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep5 : evalStepV2 p1 (stateV2 (frameV2 1 0 4 l4) cm m0) =
        .step (stateV2 (frameV2 1 0 5 l5) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep6 : evalStepV2 p1 (stateV2 (frameV2 1 0 5 l5) cm m0) =
        .step (stateV2 (frameV2 1 0 6 l6) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l5) hChkSh rfl rfl)
      exact evalRvalueV2_ref_deref_ok rfl rfl rfl hRefSh
    have hStep7 : evalStepV2 p1 (stateV2 (frameV2 1 0 6 l6) cm m0) =
        .step (stateV2 (frameV2 1 1 0 l7) cm m0) := by
      refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .scalar lenSv)
        rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
      · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
          execCoreCallWithMemOutcome execCoreCallOp
        dsimp only
        rw [show (!(MirTy.int .isize false).beq (.int .isize false)) = false from rfl,
            if_bool_false, hRefSh]
      · unfold writePlaceV2
        dsimp only [resolvePlaceDestV2]
        exact writePlaceDestV2_immediate_ok (locals := _) hChkLen rfl rfl
    have hStep8 : evalStepV2 p1 (stateV2 (frameV2 1 1 0 l7) cm m0) =
        .step (stateV2 (frameV2 1 1 1 l8) cm m0) :=
      evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
    have hStep9 : evalStepV2 p1 (stateV2 (frameV2 1 1 1 l8) cm m0) =
        .step (stateV2 (frameV2 1 1 2 l9) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l8') rfl rfl rfl)
      unfold evalRvalueV2; dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_1.locals l8 m0 (.move ⟨5, []⟩) = .ok (.scalar idxSv, l8m, m0) from rfl]
      dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_1.locals l8m m0 (.move ⟨6, []⟩) = .ok (.scalar lenSv, l8', m0) from rfl]
      dsimp only
      rw [hEvalLt]
    cases hCmp : Nat.blt idxSv.bits.toNat len.toNat with
    | false =>
      let l10 : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
      let l11 : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
      let l12 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l13 : List LocalSlot := [.immediate (some (.bool false)), s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l14 : List LocalSlot := [.immediate (some (.bool false)), s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, n, n]
      have hStep10 : evalStepV2 p1 (stateV2 (frameV2 1 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 1 4 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p1 (stateV2 (frameV2 1 4 0 l10) cm m0) =
          .step (stateV2 (frameV2 1 4 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p1 (stateV2 (frameV2 1 4 1 l11) cm m0) =
          .step (stateV2 (frameV2 1 4 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p1 (stateV2 (frameV2 1 4 2 l12) cm m0) =
          .step (stateV2 (frameV2 1 4 3 l13) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l12) rfl rfl rfl)
      have hStep14 : evalStepV2 p1 (stateV2 (frameV2 1 4 3 l13) cm m0) =
          .step (stateV2 (frameV2 1 5 0 l13) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep15 : evalStepV2 p1 (stateV2 (frameV2 1 5 0 l13) cm m0) =
          .step (stateV2 (frameV2 1 5 1 l14) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p1 (stateV2 (frameV2 1 5 1 l14) cm m0) =
          .done (.returned ⟨.bool false, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.bool false, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_done hStep16 rfl))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; exact hRes.2
    | true =>
      have hIdxLt : idxSv.bits.toNat < len.toNat := nat_lt_of_blt hCmp
      have hLenPos : 0 < len.toNat := Nat.lt_of_le_of_lt (Nat.zero_le _) hIdxLt
      have hSliceChk : sliceFromRawPartsCheck m0 true 1 0 pv len = .ok (.slicePtr pv len) := by
        let ⟨_, hSC⟩ := refValidInMem_mut_slice_int m0 .i8 pv len hRefMut
        dsimp only [intLayout] at hSC
        have hEq := hSC
        unfold sliceFromRawPartsCheck at hEq
        cases hSR : sliceRefRawCheck m0 true 1 0 pv len with
        | error k => rw [hSR] at hEq; cases hEq
        | ok optA =>
          rw [hSR] at hEq
          cases optA with
          | none => cases hEq; exact hSC
          | some a =>
            dsimp only at hEq
            cases hI : isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take (len.toNat * 1)) with
            | false => rw [hI] at hEq; cases hEq
            | true => rw [hI] at hEq; cases hEq; exact hSC
      let ⟨aid, a, hAid, hFind, hLive, hMut, hBndAll, _⟩ :=
        sliceFromRawPartsCheck_mut_nonempty_inv cm 1 0 pv len (by decide) hLenPos hSliceChk
      have hElemBnd0 : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 1) 1 = true :=
        isInBounds_elem a pv.offsetBytes.toNat idxSv.bits.toNat len.toNat 1 hIdxLt hBndAll
      have hElemBnd : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat) 1 = true := by
        rw [Nat.mul_one] at hElemBnd0; exact hElemBnd0
      have hElemAln : isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat) 0 = true :=
        isAligned_zero a _
      let ⟨m', hStore⟩ := storeWord_at_ok .i8 1 0 cm aid (pv.offsetBytes.toNat + idxSv.bits.toNat)
        a valSv rfl rfl rfl hChk2 hFind hLive hMut hElemBnd hElemAln
      let l10 : List LocalSlot := [n, s1, s2, s3, n, n, n, .dead, .dead, .dead, n, n, n]
      let l11 : List LocalSlot := [n, s1, s2, s3, n, n, .dead, .dead, .dead, .dead, n, n, n]
      let l12 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, n, n]
      let l13 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, n, .dead, n, n, n]
      let l14 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, .dead, n, n, n]
      let l15 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, n, n, n, n]
      let l16 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, n, n]
      let l17 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, s1, n, n]
      let l18 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), n]
      let l19 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), .immediate (some (.bool true))]
      let l20 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, s3, s2, n, .immediate (some (.scalar lenSv)), n]
      let l21 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, n, s2, n, .immediate (some (.scalar lenSv)), n]
      let l22 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, s2, n, .immediate (some (.scalar lenSv)), n]
      let l23 : List LocalSlot := [n, s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      let l24 : List LocalSlot := [.immediate (some (.bool true)), s1, s2, s3, n, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      let l25 : List LocalSlot := [.immediate (some (.bool true)), s1, s2, s3, .dead, .dead, .dead, .dead, .dead, .dead, n, .immediate (some (.scalar lenSv)), n]
      have hStep10 : evalStepV2 p1 (stateV2 (frameV2 1 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 1 2 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p1 (stateV2 (frameV2 1 2 0 l10) cm m0) =
          .step (stateV2 (frameV2 1 2 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p1 (stateV2 (frameV2 1 2 1 l11) cm m0) =
          .step (stateV2 (frameV2 1 2 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p1 (stateV2 (frameV2 1 2 2 l12) cm m0) =
          .step (stateV2 (frameV2 1 2 3 l13) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p1 (stateV2 (frameV2 1 2 3 l13) cm m0) =
          .step (stateV2 (frameV2 1 2 4 l14) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) hChk2 rfl rfl)
      have hStep15 : evalStepV2 p1 (stateV2 (frameV2 1 2 4 l14) cm m0) =
          .step (stateV2 (frameV2 1 2 5 l15) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p1 (stateV2 (frameV2 1 2 5 l15) cm m0) =
          .step (stateV2 (frameV2 1 2 6 l16) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l15) hChk1 rfl rfl)
      have hStep17 : evalStepV2 p1 (stateV2 (frameV2 1 2 6 l16) cm m0) =
          .step (stateV2 (frameV2 1 2 7 l17) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l16) hChkRaw rfl rfl)
        unfold evalRvalueV2 evalFakeAddressOfRvalueV2; dsimp only
        rw [show Trusted.MirSemantics.getElem? Captured.body_1.locals 1 =
              some (.ref .mut (.slice (.int .i8 false))) from rfl,
            show Trusted.MirSemantics.getElem? l16 1 = some s1 from rfl]
        dsimp only [s1]
        rw [show (isOverflowPairTy (.slice (.int .i8 false)) ||
              !MirTy.beq (.rawPtr .shared (.slice (.int .i8 false)))
                (.rawPtr .shared (.slice (.int .i8 false)))) = false from rfl,
            if_bool_false]
        unfold refValidInMemWithVTables; dsimp only; rw [hRefMut]
      have hStep18 : evalStepV2 p1 (stateV2 (frameV2 1 2 7 l17) cm m0) =
          .step (stateV2 (frameV2 1 2 8 l18) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l16) hChkLen rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalOperandToSlotV2 Captured.body_1.locals l17 m0 (.move ⟨10, []⟩) =
              .ok (.rawPtr .shared (.slice (.int .i8 false)), some (.slicePtr pv len), l16, m0) from rfl]
        dsimp only [lenSv]
        rw [show (!(MirTy.int IntWidth.isize false).beq (MirTy.int IntWidth.isize false)) = false from rfl,
            if_bool_false]
      have hStep19 : evalStepV2 p1 (stateV2 (frameV2 1 2 8 l18) cm m0) =
          .step (stateV2 (frameV2 1 2 9 l19) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l18) rfl rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_1.locals l18 m0 (.copy ⟨9, []⟩) = .ok (.scalar idxSv, l18, m0) from rfl]
        dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_1.locals l18 m0 (.copy ⟨11, []⟩) = .ok (.scalar lenSv, l18, m0) from rfl]
        dsimp only
        rw [hEvalLt, hCmp]
      have hStep20 : evalStepV2 p1 (stateV2 (frameV2 1 2 9 l19) cm m0) =
          .step (stateV2 (frameV2 1 3 0 l20) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        rfl
      have hResolveDest : resolvePlaceDestV2 Captured.body_1.locals l20 m0
          ⟨1, [.deref, .index 9]⟩ (.int .i8 false) =
          .ok (.derefSlice (.int .i8 false) aid (pv.offsetBytes.toNat + idxSv.bits.toNat)) := by
        unfold resolvePlaceDestV2; dsimp only
        unfold resolveIndexProjsV2
        unfold resolveIndexProjsV2 readIndexLocalV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_1.locals 9 = some (.int .isize false) from rfl,
            show Trusted.MirSemantics.getElem? l20 9 = some s2 from rfl]
        dsimp only [s2]
        rw [hIdxW, hIdxS, show (IntWidth.isize.beq .isize && !false) = true from rfl, if_bool_true]
        dsimp only [consResolvedProjV2, resolveIndexProjsV2]
        rw [show Trusted.MirSemantics.getElem? Captured.body_1.locals 1 =
              some (.ref .mut (.slice (.int .i8 false))) from rfl,
            show Trusted.MirSemantics.getElem? l20 1 = some s1 from rfl]
        dsimp only [s1]
        rw [show isUnsizedTy (.slice (.int .i8 false)) = true from rfl, if_bool_true,
            show (!Mutability.beq .mut .mut) = false from rfl, if_bool_false]
        unfold sliceElemAddrV2 constantIndexOffset
        rw [show layoutOfTyV2 (.int .i8 false) = some ⟨1, 0⟩ from rfl]
        dsimp only
        have hIdxLe : Nat.ble (idxSv.bits.toNat + 1) len.toNat = true := Nat.ble_eq_true_of_le hIdxLt
        rw [hIdxLe, show (!true) = false from rfl, if_bool_false,
            if_bool_false, hCmp, show (!true) = false from rfl, if_bool_false]
        dsimp only [projectMemoryLayoutV2]
        rw [hAid]; dsimp only
        rw [show findAllocation aid m0.allocations = some a from hFind]; dsimp only
        rw [Nat.mul_one, hLive, hElemBnd, hElemAln, show (!true || !true || !true) = false from rfl, if_bool_false]
        dsimp only
        rw [Nat.add_zero, show (!MirTy.beq (.int .i8 false) (.int .i8 false)) = false from rfl, if_bool_false]
      have hStep21 : evalStepV2 p1 (stateV2 (frameV2 1 3 0 l20) cm m0) =
          .step (stateV2 (frameV2 1 3 1 l21) cm m') := by
        refine (evalStepV2_stmt rfl rfl rfl).trans ?_
        unfold evalStatementV2; dsimp only
        rw [show placeStaticTyV2 Captured.body_1.locals ⟨1, [.deref, .index 9]⟩ = some (.int .i8 false) from rfl]
        dsimp only
        rw [hResolveDest]; dsimp only
        rw [show evalRvalueV2 Captured.body_1.locals l20 m0 (.int .i8 false)
              (.use (.move ⟨8, []⟩)) Captured.body_1.vtables = .ok (.scalar valSv, l21, m0) from rfl]
        dsimp only
        rw [writePlaceDestV2_derefSlice_ok hChk2 hFind hLive hStore]
        dsimp only; rfl
      have hStep22 : evalStepV2 p1 (stateV2 (frameV2 1 3 1 l21) cm m') =
          .step (stateV2 (frameV2 1 3 2 l22) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep23 : evalStepV2 p1 (stateV2 (frameV2 1 3 2 l22) cm m') =
          .step (stateV2 (frameV2 1 3 3 l23) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep24 : evalStepV2 p1 (stateV2 (frameV2 1 3 3 l23) cm m') =
          .step (stateV2 (frameV2 1 3 4 l24) cm m') :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l23) rfl rfl rfl)
      have hStep25 : evalStepV2 p1 (stateV2 (frameV2 1 3 4 l24) cm m') =
          .step (stateV2 (frameV2 1 5 0 l24) cm m') :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep26 : evalStepV2 p1 (stateV2 (frameV2 1 5 0 l24) cm m') =
          .step (stateV2 (frameV2 1 5 1 l25) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep27 : evalStepV2 p1 (stateV2 (frameV2 1 5 1 l25) cm m') =
          .done (.returned ⟨.bool true, extractReturnMemoryV2 cm m' []⟩) := rfl
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_step hStep16 (runsV2_step hStep17 (runsV2_step hStep18
                    (runsV2_step hStep19 (runsV2_step hStep20 (runsV2_step hStep21
                      (runsV2_step hStep22 (runsV2_step hStep23 (runsV2_step hStep24
                        (runsV2_step hStep25 (runsV2_step hStep26 (runsV2_done hStep27 rfl)))))))))))))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp, hAid]
      exact ⟨m', hStore, hRes.2⟩

-- ============================================================================
-- Body 2: `unsafe fn load_bitpacked_u64_at(p: *const u64, idx: usize) -> u64`
-- ============================================================================

private theorem body2_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_2 q)
    (hSafe : Spec.loadU64AtSafety q) :
    WellFormedV2 (entryProgForBody Captured.program 2) q ∧
    match q.args with
    | [.ptr pv, .scalar idxSv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ v : Val,
          loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
            ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ = .ok (some v) ∧
          BehaviorV2 (entryProgForBody Captured.program 2) q
            (TerminalOut.returned ⟨v, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, hArgsEq, hChk0, hChk1⟩ := checkArgsMatchV2_pair_inv hArgsMatch
    let ⟨pv, hV0, hPvW⟩ := checkValV2_rawPtr_u64_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    subst hArgsEq hV0 hV1
    unfold Spec.loadU64AtSafety at hSafe
    dsimp only at hSafe
    let ⟨hDeltaLt, hOffNoWrap, hSafeRest⟩ := hSafe
    cases hAid : pv.allocId with
    | none => rw [hAid] at hSafeRest; exact False.elim hSafeRest
    | some aid =>
      rw [hAid] at hSafeRest
      let ⟨a, hFind, hLive, hBounds, hAlign, hInit⟩ := hSafeRest
      let off' := pv.offsetBytes.toNat + idxSv.bits.toNat * 8
      have hOffLeLen : Nat.ble off' a.bytes.length = true := by
        have hB : off' + 8 ≤ a.bytes.length := Nat.le_of_ble_eq_true hBounds
        exact Nat.ble_eq_true_of_le (Nat.le_trans (Nat.le_add_right off' 8) hB)
      let pv' : PtrVal := { pv with offsetBytes := UInt64.ofNat off' }
      have hPv'Off : pv'.offsetBytes.toNat = off' :=
        Nat.mod_eq_of_lt (nat_lt_of_blt hOffNoWrap)
      have hChkPv' : checkValV2 (.ptr pv') (.rawPtr .shared (.int .i64 false)) = true := by
        unfold checkValV2; dsimp only [pv']; rw [hPvW]; rfl
      let ⟨outSv, hLoad, hChkOut⟩ := loadU64_at_ok cm aid off' a hFind hLive hBounds hAlign hInit
      have hEntryEq :
          entryMemoryForArgsV2 cm
            ((Captured.body_2.locals.drop 1).take Captured.body_2.argumentCount)
            [.ptr pv, .scalar idxSv] = entryMemoryWithCaller cm := by
        apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
        dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
        rw [hAid]; dsimp only [Option.getD]
        rw [nat_max_zero 0, nat_max_zero aid]
        exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
      let p2 := entryProgForBody Captured.program 2
      let m0 := entryMemoryWithCaller cm
      let n : LocalSlot := .immediate none
      let s1 : LocalSlot := .immediate (some (.ptr pv))
      let s2 : LocalSlot := .immediate (some (.scalar idxSv))
      let l0 : List LocalSlot := [n, s1, s2, .dead, .dead, .dead]
      let l1 : List LocalSlot := [n, s1, s2, n, .dead, .dead]
      let l2 : List LocalSlot := [n, s1, s2, n, n, .dead]
      let l3 : List LocalSlot := [n, s1, s2, n, s1, .dead]
      let l4 : List LocalSlot := [n, s1, s2, n, s1, n]
      let l5 : List LocalSlot := [n, s1, s2, n, s1, s2]
      let l6 : List LocalSlot := [n, s1, s2, .immediate (some (.ptr pv')), n, n]
      let l7 : List LocalSlot := [n, s1, s2, .immediate (some (.ptr pv')), n, .dead]
      let l8 : List LocalSlot := [n, s1, s2, .immediate (some (.ptr pv')), .dead, .dead]
      let l9 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .immediate (some (.ptr pv')), .dead, .dead]
      let l10 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .dead, .dead, .dead]
      have hStep0 : initStateV2 p2 ⟨[.ptr pv, .scalar idxSv], cm⟩ =
          .ok (stateV2 (frameV2 2 0 0 l0) cm m0) := by
        dsimp only [m0]; rw [← hEntryEq]
        exact initStateV2_ok_of (p := p2) (q := ⟨[.ptr pv, .scalar idxSv], cm⟩)
          (body := Captured.body_2)
          rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
          hArgsMatch hRefs hDisj
      have hStep1 : evalStepV2 p2 (stateV2 (frameV2 2 0 0 l0) cm m0) =
          .step (stateV2 (frameV2 2 0 1 l1) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep2 : evalStepV2 p2 (stateV2 (frameV2 2 0 1 l1) cm m0) =
          .step (stateV2 (frameV2 2 0 2 l2) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep3 : evalStepV2 p2 (stateV2 (frameV2 2 0 2 l2) cm m0) =
          .step (stateV2 (frameV2 2 0 3 l3) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l2) hChk0 rfl rfl)
      have hStep4 : evalStepV2 p2 (stateV2 (frameV2 2 0 3 l3) cm m0) =
          .step (stateV2 (frameV2 2 0 4 l4) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep5 : evalStepV2 p2 (stateV2 (frameV2 2 0 4 l4) cm m0) =
          .step (stateV2 (frameV2 2 0 5 l5) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l4) hChk1 rfl rfl)
      have hStep6 : evalStepV2 p2 (stateV2 (frameV2 2 0 5 l5) cm m0) =
          .step (stateV2 (frameV2 2 1 0 l6) cm m0) := by
        refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .ptr pv')
          rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
        · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
            execCoreCallWithMemOutcome execCoreCallOp ptrAddInMem
          dsimp only
          rw [show (!Mutability.beq .shared .shared || !MirTy.beq (.int .i64 false) (.int .i64 false) ||
                    !MirTy.beq (.rawPtr .shared (.int .i64 false)) (.rawPtr .shared (.int .i64 false)) ||
                    isUnsizedTy (.int .i64 false)) = false from rfl,
              if_bool_false,
              show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
          dsimp only
          rw [hDeltaLt, show (!true) = false from rfl, if_bool_false, hAid]
          dsimp only
          rw [show findAllocation aid m0.allocations = some a from hFind]
          dsimp only
          rw [hLive, hOffLeLen, show (!true || !true) = false from rfl, if_bool_false]
          dsimp only [pv']; rw [hAid]
        · unfold writePlaceV2
          dsimp only [resolvePlaceDestV2]
          exact writePlaceDestV2_immediate_ok (locals := _) hChkPv' rfl rfl
      have hStep7 : evalStepV2 p2 (stateV2 (frameV2 2 1 0 l6) cm m0) =
          .step (stateV2 (frameV2 2 1 1 l7) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep8 : evalStepV2 p2 (stateV2 (frameV2 2 1 1 l7) cm m0) =
          .step (stateV2 (frameV2 2 1 2 l8) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hReadPtr : readPlaceV2 Captured.body_2.locals l8 m0 false ⟨3, [.deref]⟩ =
          .ok (.int .i64 false, some (.scalar outSv), l8, m0) := by
        unfold readPlaceV2
        change (match pv'.allocId with
          | none => _
          | some aid =>
            match loadIndirectV2 m0 (.int .i64 false) ⟨aid, pv'.offsetBytes.toNat⟩ with
            | Except.error k => Except.error k
            | Except.ok optVal => Except.ok (MirTy.int IntWidth.i64 false, optVal, l8, m0)) = _
        have hPv'Aid : pv'.allocId = some aid := hAid
        rw [hPv'Aid]; dsimp only
        rw [hPv'Off, hLoad]
      have hStep9 : evalStepV2 p2 (stateV2 (frameV2 2 1 2 l8) cm m0) =
          .step (stateV2 (frameV2 2 1 3 l9) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l8) hChkOut rfl rfl)
        unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadPtr]; rfl
      have hStep10 : evalStepV2 p2 (stateV2 (frameV2 2 1 3 l9) cm m0) =
          .step (stateV2 (frameV2 2 1 4 l10) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep11 : evalStepV2 p2 (stateV2 (frameV2 2 1 4 l10) cm m0) =
          .done (.returned ⟨.scalar outSv, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.scalar outSv, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_done hStep11 rfl)))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hAid]
      exact ⟨.scalar outSv, hLoad, hRes.2⟩

-- ============================================================================
-- Body 3: `unsafe fn store_bitpacked_u64_at(p: *mut u64, idx: usize, val: u64)`
-- ============================================================================

private theorem body3_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_3 q)
    (hSafe : Spec.storeU64AtSafety q) :
    WellFormedV2 (entryProgForBody Captured.program 3) q ∧
    match q.args with
    | [.ptr pv, .scalar idxSv, .scalar valSv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ m' : MemoryState,
          storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
            ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ (.scalar valSv) = .ok m' ∧
          BehaviorV2 (entryProgForBody Captured.program 3) q
            (TerminalOut.returned ⟨.unit, extractReturnMemoryV2 q.callerMem m' []⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, v2, hArgsEq, hChk0, hChk1, hChk2⟩ := checkArgsMatchV2_triple_inv hArgsMatch
    let ⟨pv, hV0, hPvW⟩ := checkValV2_rawPtr_u64_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    let ⟨valSv, hV2, hValW, hValS, hValT⟩ := checkValV2_int_inv hChk2
    subst hArgsEq hV0 hV1 hV2
    unfold Spec.storeU64AtSafety at hSafe
    dsimp only at hSafe
    let ⟨hDeltaLt, hOffNoWrap, hSafeRest⟩ := hSafe
    cases hAid : pv.allocId with
    | none => rw [hAid] at hSafeRest; exact False.elim hSafeRest
    | some aid =>
      rw [hAid] at hSafeRest
      let ⟨a, hFind, hLive, hMut, hBounds, hAlign⟩ := hSafeRest
      let off' := pv.offsetBytes.toNat + idxSv.bits.toNat * 8
      have hOffLeLen : Nat.ble off' a.bytes.length = true := by
        have hB : off' + 8 ≤ a.bytes.length := Nat.le_of_ble_eq_true hBounds
        exact Nat.ble_eq_true_of_le (Nat.le_trans (Nat.le_add_right off' 8) hB)
      let pv' : PtrVal := { pv with offsetBytes := UInt64.ofNat off' }
      have hPv'Off : pv'.offsetBytes.toNat = off' :=
        Nat.mod_eq_of_lt (nat_lt_of_blt hOffNoWrap)
      have hChkPv' : checkValV2 (.ptr pv') (.rawPtr .mut (.int .i64 false)) = true := by
        unfold checkValV2; dsimp only [pv']; rw [hPvW]; rfl
      let ⟨m', hStore⟩ := storeWord_at_ok .i64 8 3 cm aid off' a valSv rfl rfl rfl
        hChk2 hFind hLive hMut hBounds hAlign
      have hStorePv' : storeIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
          ⟨aid, pv'.offsetBytes.toNat⟩ (.scalar valSv) = .ok m' := by
        rw [hPv'Off]; exact hStore
      have hEntryEq :
          entryMemoryForArgsV2 cm
            ((Captured.body_3.locals.drop 1).take Captured.body_3.argumentCount)
            [.ptr pv, .scalar idxSv, .scalar valSv] = entryMemoryWithCaller cm := by
        apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
        dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
        rw [hAid]; dsimp only [Option.getD]
        rw [nat_max_zero 0, nat_max_zero 0, nat_max_zero aid]
        exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
      let p3 := entryProgForBody Captured.program 3
      let m0 := entryMemoryWithCaller cm
      let u0 : LocalSlot := .immediate (some .unit)
      let n : LocalSlot := .immediate none
      let s1 : LocalSlot := .immediate (some (.ptr pv))
      let s2 : LocalSlot := .immediate (some (.scalar idxSv))
      let s3 : LocalSlot := .immediate (some (.scalar valSv))
      let l0 : List LocalSlot := [u0, s1, s2, s3, .dead, .dead, .dead, .dead]
      let l1 : List LocalSlot := [u0, s1, s2, s3, n, .dead, .dead, .dead]
      let l2 : List LocalSlot := [u0, s1, s2, s3, s3, .dead, .dead, .dead]
      let l3 : List LocalSlot := [u0, s1, s2, s3, s3, n, .dead, .dead]
      let l4 : List LocalSlot := [u0, s1, s2, s3, s3, n, n, .dead]
      let l5 : List LocalSlot := [u0, s1, s2, s3, s3, n, s1, .dead]
      let l6 : List LocalSlot := [u0, s1, s2, s3, s3, n, s1, n]
      let l7 : List LocalSlot := [u0, s1, s2, s3, s3, n, s1, s2]
      let l8 : List LocalSlot := [u0, s1, s2, s3, s3, .immediate (some (.ptr pv')), n, n]
      let l9 : List LocalSlot := [u0, s1, s2, s3, s3, .immediate (some (.ptr pv')), n, .dead]
      let l10 : List LocalSlot := [u0, s1, s2, s3, s3, .immediate (some (.ptr pv')), .dead, .dead]
      let l11 : List LocalSlot := [u0, s1, s2, s3, n, .immediate (some (.ptr pv')), .dead, .dead]
      let l12 : List LocalSlot := [u0, s1, s2, s3, .dead, .immediate (some (.ptr pv')), .dead, .dead]
      let l13 : List LocalSlot := [u0, s1, s2, s3, .dead, .dead, .dead, .dead]
      have hStep0 : initStateV2 p3 ⟨[.ptr pv, .scalar idxSv, .scalar valSv], cm⟩ =
          .ok (stateV2 (frameV2 3 0 0 l0) cm m0) := by
        dsimp only [m0]; rw [← hEntryEq]
        exact initStateV2_ok_of (p := p3) (q := ⟨[.ptr pv, .scalar idxSv, .scalar valSv], cm⟩)
          (body := Captured.body_3)
          rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
          hArgsMatch hRefs hDisj
      have hStep1 : evalStepV2 p3 (stateV2 (frameV2 3 0 0 l0) cm m0) =
          .step (stateV2 (frameV2 3 0 1 l1) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep2 : evalStepV2 p3 (stateV2 (frameV2 3 0 1 l1) cm m0) =
          .step (stateV2 (frameV2 3 0 2 l2) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l1) hChk2 rfl rfl)
      have hStep3 : evalStepV2 p3 (stateV2 (frameV2 3 0 2 l2) cm m0) =
          .step (stateV2 (frameV2 3 0 3 l3) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep4 : evalStepV2 p3 (stateV2 (frameV2 3 0 3 l3) cm m0) =
          .step (stateV2 (frameV2 3 0 4 l4) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep5 : evalStepV2 p3 (stateV2 (frameV2 3 0 4 l4) cm m0) =
          .step (stateV2 (frameV2 3 0 5 l5) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l4) hChk0 rfl rfl)
      have hStep6 : evalStepV2 p3 (stateV2 (frameV2 3 0 5 l5) cm m0) =
          .step (stateV2 (frameV2 3 0 6 l6) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep7 : evalStepV2 p3 (stateV2 (frameV2 3 0 6 l6) cm m0) =
          .step (stateV2 (frameV2 3 0 7 l7) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l6) hChk1 rfl rfl)
      have hStep8 : evalStepV2 p3 (stateV2 (frameV2 3 0 7 l7) cm m0) =
          .step (stateV2 (frameV2 3 1 0 l8) cm m0) := by
        refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .ptr pv')
          rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
        · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
            execCoreCallWithMemOutcome execCoreCallOp ptrAddInMem
          dsimp only
          rw [show (!Mutability.beq .mut .mut || !MirTy.beq (.int .i64 false) (.int .i64 false) ||
                    !MirTy.beq (.rawPtr .mut (.int .i64 false)) (.rawPtr .mut (.int .i64 false)) ||
                    isUnsizedTy (.int .i64 false)) = false from rfl,
              if_bool_false,
              show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
          dsimp only
          rw [hDeltaLt, show (!true) = false from rfl, if_bool_false, hAid]
          dsimp only
          rw [show findAllocation aid m0.allocations = some a from hFind]
          dsimp only
          rw [hLive, hOffLeLen, show (!true || !true) = false from rfl, if_bool_false]
          dsimp only [pv']; rw [hAid]
        · unfold writePlaceV2
          dsimp only [resolvePlaceDestV2]
          exact writePlaceDestV2_immediate_ok (locals := _) hChkPv' rfl rfl
      have hStep9 : evalStepV2 p3 (stateV2 (frameV2 3 1 0 l8) cm m0) =
          .step (stateV2 (frameV2 3 1 1 l9) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep10 : evalStepV2 p3 (stateV2 (frameV2 3 1 1 l9) cm m0) =
          .step (stateV2 (frameV2 3 1 2 l10) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep11 : evalStepV2 p3 (stateV2 (frameV2 3 1 2 l10) cm m0) =
          .step (stateV2 (frameV2 3 1 3 l11) cm m') := by
        refine (evalStepV2_stmt rfl rfl rfl).trans ?_
        unfold evalStatementV2; dsimp only
        rw [show placeStaticTyV2 Captured.body_3.locals ⟨5, [.deref]⟩ = some (.int .i64 false) from rfl]
        dsimp only
        rw [show resolvePlaceDestV2 Captured.body_3.locals l10 m0 ⟨5, [.deref]⟩ (.int .i64 false) =
              .ok (.deref (.int .i64 false) ⟨8, 3⟩ pv') from rfl]
        dsimp only
        rw [show evalRvalueV2 Captured.body_3.locals l10 m0 (.int .i64 false)
              (.use (.move ⟨4, []⟩)) Captured.body_3.vtables = .ok (.scalar valSv, l11, m0) from rfl]
        dsimp only
        have hPv'Aid : pv'.allocId = some aid := hAid
        rw [writePlaceDestV2_deref_u64_ok hChk2 hPv'Aid hFind hLive hMut hStorePv']
        dsimp only; rfl
      have hStep12 : evalStepV2 p3 (stateV2 (frameV2 3 1 3 l11) cm m') =
          .step (stateV2 (frameV2 3 1 4 l12) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p3 (stateV2 (frameV2 3 1 4 l12) cm m') =
          .step (stateV2 (frameV2 3 1 5 l13) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p3 (stateV2 (frameV2 3 1 5 l13) cm m') =
          .step (stateV2 (frameV2 3 1 6 l13) cm m') :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) rfl rfl rfl)
      have hStep15 : evalStepV2 p3 (stateV2 (frameV2 3 1 6 l13) cm m') =
          .done (.returned ⟨.unit, extractReturnMemoryV2 cm m' []⟩) := rfl
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_done hStep15 rfl)))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hAid]
      exact ⟨m', hStore, hRes.2⟩

-- ============================================================================
-- Top-level theorem
-- ============================================================================

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro defId body hFound
    cases defId with
    | zero =>
      have hEq : Captured.body_0 = body := Option.some.inj hFound
      subst hEq
      refine ⟨hFound, rfl, fun q hValid _ => (body0_correct q hValid).1⟩
    | succ d1 =>
      cases d1 with
      | zero =>
        have hEq : Captured.body_1 = body := Option.some.inj hFound
        subst hEq
        refine ⟨hFound, rfl, fun q hValid _ => (body1_correct q hValid).1⟩
      | succ d2 =>
        cases d2 with
        | zero =>
          have hEq : Captured.body_2 = body := Option.some.inj hFound
          subst hEq
          refine ⟨hFound, rfl, fun q hValid hSafe => (body2_correct q hValid (hSafe rfl)).1⟩
        | succ d3 =>
          cases d3 with
          | zero =>
            have hEq : Captured.body_3 = body := Option.some.inj hFound
            subst hEq
            refine ⟨hFound, rfl, fun q hValid hSafe => (body3_correct q hValid (hSafe rfl)).1⟩
          | succ _ => cases hFound
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro q hValid
      exact (body0_correct q hValid).2
    · intro q hValid
      exact (body1_correct q hValid).2
    · intro q hValid hSafe
      exact (body2_correct q hValid hSafe).2
    · intro q hValid hSafe
      exact (body3_correct q hValid hSafe).2

end Proof
