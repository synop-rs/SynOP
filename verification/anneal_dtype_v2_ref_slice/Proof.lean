module
prelude
import Init.Data.BitVec.Lemmas
import Init.Data.Int.Order
import Init.Data.Nat.Lemmas
import Init.Data.List.Lemmas
import Spec
public import Expected
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory.RefValidCore
import Anneal.MirWp.V2Memory.Refs
import Anneal.MirWp.V2ReturnMem
import Anneal.MirWp.V2StepShield

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

-- ============================================================================
-- Shared arithmetic, list, memory, and validity lemmas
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
  | true =>
    have hLt : a < b := nat_lt_of_blt h
    exact decide_eq_true (Int.ofNat_lt.mpr hLt)
  | false =>
    have hNot : ¬ (a < b) := fun hLt => by
      have hT := nat_blt_of_lt hLt
      rw [hT] at h; cases h
    exact decide_eq_false (fun hInt => hNot (Int.ofNat_lt.mp hInt))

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
      have hTrunc : truncateBits sv.width sv.bits = sv.bits := eq_of_beq hEq
      exact ⟨sv, rfl, rfl, rfl, hTrunc⟩
  | boxPtr _ opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | optionVal opt => cases opt <;> unfold checkValV2 at h <;> cases h
  | ptr _ | slicePtr _ _ | dynPtr _ _ | dynMeta _ | vec _ _ _
  | rangeTo _ | rangeFrom _ | range _ _ | bool _ | char _
  | ordering _ | unit | enumVal _ _ | adtVal _ _ | tuple _ | array _ | bytes _ =>
    unfold checkValV2 at h
    cases h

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

private theorem checkValV2_ref_u64_inv {v : Val} {m : Mutability}
    (h : checkValV2 v (.ref m (.int .i64 false)) = true) :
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
    unfold checkValV2 at h
    cases h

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
    unfold checkValV2 at h
    cases h

private theorem decodeValV2_u64_inv {bs : List AllocByte} {v : Val}
    (h : decodeValV2 profileV2TargetEndian (.int .i64 false) bs = .ok (some v)) :
    ∃ sv : ScalarVal,
      v = .scalar sv ∧
      sv.width = .i64 ∧
      sv.signed = false ∧
      truncateBits .i64 sv.bits = sv.bits := by
  unfold decodeValV2 decodeVal at h
  rw [show layoutOfTy (.int .i64 false) = some ⟨8, 3⟩ from rfl] at h
  dsimp only at h
  cases hLen : Nat.beq bs.length 8 with
  | false => rw [hLen] at h; cases h
  | true =>
    rw [hLen] at h
    cases hInit : initBytes? bs with
    | none => rw [hInit] at h; cases h
    | some raw =>
      rw [hInit] at h
      let bits := BitVec.ofNat 128 (decodeUInt profileV2TargetEndian raw)
      let trunc := truncateBits .i64 bits
      cases hNe : (trunc != bits) with
      | true =>
        change (match (if (trunc != bits) then Except.error FaultKind.unsupported
          else Except.ok (Val.scalar ⟨.i64, false, trunc⟩)) with
          | Except.ok v => Except.ok (some v)
          | Except.error k => Except.error k) = _ at h
        rw [hNe] at h; cases h
      | false =>
        change (match (if (trunc != bits) then Except.error FaultKind.unsupported
          else Except.ok (Val.scalar ⟨.i64, false, trunc⟩)) with
          | Except.ok v => Except.ok (some v)
          | Except.error k => Except.error k) = _ at h
        rw [hNe] at h
        cases h
        exact ⟨⟨.i64, false, trunc⟩, rfl, rfl, rfl, truncateBits_idem .i64 bits⟩

/-- Invert `refValidInMem` for `&mut u64` in `entryMemoryWithCaller cm`. -/
private theorem refValid_mut_u64_inv (cm : CallerMemory) (pv : PtrVal)
    (hRef : refValidInMem (entryMemoryWithCaller cm) .mut (.int .i64 false) (.ptr pv) = .ok ()) :
    ∃ (aid : AllocId) (a : Allocation) (sv : ScalarVal),
      pv.allocId = some aid ∧
      findAllocation aid cm.allocations = some a ∧
      a.live = true ∧
      a.mutability = .mut ∧
      isInBounds a pv.offsetBytes.toNat 8 = true ∧
      isAligned a pv.offsetBytes.toNat 3 = true ∧
      loadIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
        ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar sv)) ∧
      sv.width = .i64 ∧
      sv.signed = false ∧
      truncateBits .i64 sv.bits = sv.bits := by
  unfold refValidInMem at hRef
  rw [show isSupportedV2PointeeTy (.int .i64 false) = true from rfl,
      show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl] at hRef
  dsimp only at hRef
  cases hAid : pv.allocId with
  | none =>
    rw [hAid] at hRef
    dsimp only at hRef
    cases hNull : Nat.beq pv.offsetBytes.toNat 0 <;> rw [hNull] at hRef <;> cases hRef
  | some aid =>
    rw [hAid] at hRef
    dsimp only at hRef
    cases hFind : findAllocation aid cm.allocations with
    | none =>
      change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _ at hRef
      rw [hFind] at hRef; cases hRef
    | some a =>
      change (match findAllocation aid cm.allocations with | none => _ | some _ => _) = _ at hRef
      rw [hFind] at hRef; dsimp only at hRef
      cases hLive : a.live with
      | false => rw [hLive] at hRef; cases hRef
      | true =>
        cases hBnd : isInBounds a pv.offsetBytes.toNat 8 with
        | false => rw [hLive, hBnd] at hRef; cases hRef
        | true =>
          cases hAln : isAligned a pv.offsetBytes.toNat 3 with
          | false => rw [hLive, hBnd, hAln] at hRef; cases hRef
          | true =>
            rw [hLive, hBnd, hAln] at hRef
            cases hMut : a.mutability with
            | shared => rw [hMut] at hRef; cases hRef
            | «mut» =>
              rw [hMut] at hRef
              cases hDec : decodeValV2 profileV2TargetEndian (.int .i64 false)
                  ((a.bytes.drop pv.offsetBytes.toNat).take 8) with
              | error k => rw [hDec] at hRef; cases hRef
              | ok optV =>
                rw [hDec] at hRef
                cases optV with
                | none => cases hRef
                | some decVal =>
                  let ⟨sv, hEqV, hW, hS, hT⟩ := decodeValV2_u64_inv hDec
                  subst hEqV
                  have hLoad : loadIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
                      ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar sv)) := by
                    unfold loadIndirectV2
                    rw [show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
                    dsimp only
                    rw [readBytes_ok_of_alloc (m := entryMemoryWithCaller cm) hFind hLive hBnd hAln]
                    exact hDec
                  exact ⟨aid, a, sv, rfl, hFind, hLive, hMut, hBnd, hAln, hLoad, hW, hS, hT⟩

private theorem storeU64_ok (cm : CallerMemory) (pv : PtrVal) (aid : AllocId)
    (a : Allocation) (sv : ScalarVal)
    (hCheckV : checkValV2 (.scalar sv) (.int .i64 false) = true)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hMut : a.mutability = .mut)
    (hBounds : isInBounds a pv.offsetBytes.toNat 8 = true)
    (hAlign : isAligned a pv.offsetBytes.toNat 3 = true) :
    ∃ m' : MemoryState,
      storeIndirectV2 (entryMemoryWithCaller cm) (.int .i64 false)
        ⟨aid, pv.offsetBytes.toNat⟩ (.scalar sv) = .ok m' := by
  have hEnc : encodeValV2 profileV2TargetEndian (.int .i64 false) (.scalar sv) =
      .ok ((encodeUInt profileV2TargetEndian IntWidth.i64.byteSize sv.bits.toNat).map
        (fun b => AllocByte.init b none)) := by
    let ⟨sv', hEq, hW, _, _⟩ := checkValV2_int_inv hCheckV
    have hSvEq : sv = sv' := by injection hEq
    subst hSvEq
    unfold encodeValV2
    rw [hCheckV, show (!true) = false from rfl, ite_eq_right Bool.false_ne_true]
    dsimp only
    unfold encodeVal
    rw [show checkVal (.scalar sv) (.int .i64 false) = true from hCheckV,
        show (!true) = false from rfl, ite_eq_right Bool.false_ne_true]
  have hLen8 : ((encodeUInt profileV2TargetEndian IntWidth.i64.byteSize sv.bits.toNat).map
      (fun b => AllocByte.init b none)).length = 8 := rfl
  let bs := (encodeUInt profileV2TargetEndian IntWidth.i64.byteSize sv.bits.toNat).map
    (fun b => AllocByte.init b none)
  let m' : MemoryState :=
    { nextAllocId := (entryMemoryWithCaller cm).nextAllocId
      allocations := replaceAllocation
        { a with mutability := .mut, live := true, bytes := a.bytes.take pv.offsetBytes.toNat ++ bs ++ a.bytes.drop (pv.offsetBytes.toNat + 8) }
        (entryMemoryWithCaller cm).allocations
      exposedAllocs := (entryMemoryWithCaller cm).exposedAllocs }
  refine ⟨m', ?_⟩
  unfold storeIndirectV2
  rw [show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
  dsimp only
  rw [hEnc]; dsimp only
  unfold writeBytes
  rw [hLen8]; dsimp only
  change (match findAllocation aid cm.allocations with
    | none => _
    | some a => _) = _
  rw [hFind]; dsimp only
  rw [hLive, hMut, hBounds, hAlign]
  rw [show Nat.beq 8 0 = false from rfl, if_bool_false,
      show (!true || !true || !true) = false from rfl, if_bool_false]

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
  change (match findAllocation aid cm.allocations with
    | none => _
    | some a => _) = _
  rw [hFind]; dsimp only
  rw [hLive, hMut]
  rw [show (Nat.blt 0 8 && (!true || !Mutability.mut.beq Mutability.mut)) = false from rfl,
      if_bool_false, hStore]

private theorem decodeScalar_unsigned (sv : ScalarVal)
    (hS : sv.signed = false) (hT : truncateBits sv.width sv.bits = sv.bits) :
    decodeScalar sv = Int.ofNat sv.bits.toNat := by
  unfold decodeScalar
  rw [hS, hT]
  rfl

-- Sub-slice all-init preservation lemmas
private theorem isSliceAllInit_drop : ∀ (n : Nat) (xs : List AllocByte),
    isSliceAllInit xs = true → isSliceAllInit (xs.drop n) = true
  | 0, _, h => h
  | _ + 1, [], _ => rfl
  | k + 1, .init _ _ :: xs, h => isSliceAllInit_drop k xs h
  | _ + 1, .uninit :: _, h => by cases h

private theorem isSliceAllInit_take : ∀ (n : Nat) (xs : List AllocByte),
    isSliceAllInit xs = true → isSliceAllInit (xs.take n) = true
  | 0, _, _ => rfl
  | _ + 1, [], _ => rfl
  | k + 1, .init _ _ :: xs, h => isSliceAllInit_take k xs h
  | _ + 1, .uninit :: _, h => by cases h

private theorem list_drop_take_sub : ∀ (off subOff subLen totalLen : Nat) (xs : List AllocByte),
    subOff + subLen ≤ totalLen →
    (xs.drop (off + subOff)).take subLen =
      (((xs.drop off).take totalLen).drop subOff).take subLen
  | 0, 0, 0, _, _, _ => rfl
  | 0, 0, _ + 1, _, [], _ => by
    rw [List.drop_nil, List.take_nil, List.take_nil, List.drop_nil, List.take_nil]
  | 0, 0, k + 1, 0, _ :: _, hLe => nomatch hLe
  | 0, 0, k + 1, t + 1, x :: xs, hLe => by
    change x :: (xs.take k) = x :: ((xs.take t).take k)
    have hSub : 0 + k ≤ t := Nat.le_of_succ_le_succ hLe
    exact congrArg (x :: ·) (list_drop_take_sub 0 0 k t xs hSub)
  | 0, s + 1, _, _, [], _ => by
    rw [List.drop_nil, List.take_nil, List.drop_nil, List.take_nil, List.drop_nil, List.take_nil]
  | 0, s + 1, _, 0, _ :: _, hLe => by
    have : 1 ≤ 0 := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le _)) (Nat.le_trans (Nat.le_add_right (s + 1) _) hLe)
    exact nomatch this
  | 0, s + 1, k, t + 1, _ :: xs, hLe => by
    have hSub : s + k ≤ t := by
      rw [Nat.succ_add] at hLe
      exact Nat.le_of_succ_le_succ hLe
    exact list_drop_take_sub 0 s k t xs hSub
  | o + 1, _, _, _, [], _ => by
    rw [List.drop_nil, List.take_nil, List.drop_nil, List.take_nil, List.drop_nil, List.take_nil]
  | o + 1, s, k, t, _ :: xs, hLe => by
    rw [Nat.succ_add]
    exact list_drop_take_sub o s k t xs hLe

private theorem isSliceAllInit_subslice (off subOff subLen totalLen : Nat) (xs : List AllocByte)
    (hLe : subOff + subLen ≤ totalLen)
    (hInit : isSliceAllInit ((xs.drop off).take totalLen) = true) :
    isSliceAllInit ((xs.drop (off + subOff)).take subLen) = true := by
  rw [list_drop_take_sub off subOff subLen totalLen xs hLe]
  exact isSliceAllInit_take subLen _ (isSliceAllInit_drop subOff _ hInit)

private theorem isSliceAllInit_take_one (bs : List AllocByte)
    (hLen : bs.length = 1) (hInit : isSliceAllInit bs = true) :
    ∃ (b0 : UInt8) (p0 : Option AllocId), bs = [.init b0 p0] := by
  match bs, hLen, hInit with
  | [.init b0 p0], _, _ => exact ⟨b0, p0, rfl⟩

private theorem isSliceAllInit_take_eight (bs : List AllocByte)
    (hLen : bs.length = 8) (hInit : isSliceAllInit bs = true) :
    ∃ (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) (p0 p1 p2 p3 p4 p5 p6 p7 : Option AllocId),
      bs = [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
            .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7] := by
  match bs, hLen, hInit with
  | [.init b0 p0, .init b1 p1, .init b2 p2, .init b3 p3,
     .init b4 p4, .init b5 p5, .init b6 p6, .init b7 p7], _, _ =>
    exact ⟨b0, b1, b2, b3, b4, b5, b6, b7, p0, p1, p2, p3, p4, p5, p6, p7, rfl⟩

private theorem decodeUInt_little_one_lt (b0 : UInt8) :
    decodeUInt TargetEndian.little [b0] < Nat.pow 2 8 := by
  unfold decodeUInt
  have hLt := natOfLeBytes_lt [b0]
  have hEq : Nat.pow 256 [b0].length = Nat.pow 2 8 := rfl
  rw [hEq] at hLt
  exact hLt

private theorem decodeUInt_little_eight_lt (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) :
    decodeUInt TargetEndian.little [b0, b1, b2, b3, b4, b5, b6, b7] < Nat.pow 2 64 := by
  unfold decodeUInt
  have hLt := natOfLeBytes_lt [b0, b1, b2, b3, b4, b5, b6, b7]
  have hEq : Nat.pow 256 [b0, b1, b2, b3, b4, b5, b6, b7].length = Nat.pow 2 64 := by
    change Nat.pow (Nat.pow 2 8) 8 = Nat.pow 2 (8 * 8)
    exact (Nat.pow_mul 2 8 8).symm
  rw [hEq] at hLt
  exact hLt

private theorem truncateBits_i8_of_lt {n : Nat} (h : n < Nat.pow 2 8) :
    truncateBits .i8 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  apply truncateBits_of_toNat_lt
  have h256 : Nat.pow 2 8 < Nat.pow 2 128 := Nat.pow_lt_pow_right (by decide) (by decide)
  have hToNat : (BitVec.ofNat 128 n).toNat = n :=
    Nat.mod_eq_of_lt (Nat.lt_trans h h256)
  rw [hToNat]
  exact h

private theorem truncateBits_i64_of_lt {n : Nat} (h : n < Nat.pow 2 64) :
    truncateBits .i64 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n :=
  truncateBits_i64_ofNat_lt h

private theorem loadU8_ok (cm : CallerMemory) (aid : AllocId) (off : Nat)
    (a : Allocation)
    (hFind : findAllocation aid cm.allocations = some a)
    (hLive : a.live = true)
    (hBounds : isInBounds a off 1 = true)
    (hAlign : isAligned a off 0 = true)
    (hInit : isSliceAllInit ((a.bytes.drop off).take 1) = true) :
    ∃ sv : ScalarVal,
      loadIndirectV2 (entryMemoryWithCaller cm) (.int .i8 false)
        ⟨aid, off⟩ = .ok (some (.scalar sv)) ∧
      checkValV2 (.scalar sv) (.int .i8 false) = true := by
  unfold loadIndirectV2
  rw [show layoutOfTyV2 (.int .i8 false) = some ⟨1, 0⟩ from rfl]
  dsimp only
  rw [readBytes_ok_of_alloc (m := entryMemoryWithCaller cm) hFind hLive hBounds hAlign]
  have hLe : off + 1 ≤ a.bytes.length := Nat.le_of_ble_eq_true hBounds
  have hTakeLen := list_drop_take_len off 1 a.bytes hLe
  match isSliceAllInit_take_one _ hTakeLen hInit with
  | ⟨b0, p0, hEq⟩ =>
    rw [hEq]
    have hTrunc := truncateBits_i8_of_lt (decodeUInt_little_one_lt b0)
    have hBne : (truncateBits .i8 (BitVec.ofNat 128 (decodeUInt .little [b0])) !=
        BitVec.ofNat 128 (decodeUInt .little [b0])) = false := by
      rw [hTrunc]; exact bne_self_eq_false _
    have hDec : decodeValV2 profileV2TargetEndian (.int .i8 false) [.init b0 p0] =
        .ok (some (.scalar ⟨.i8, false, truncateBits .i8 (BitVec.ofNat 128 (decodeUInt .little [b0]))⟩)) := by
      change (match (if (truncateBits .i8 (BitVec.ofNat 128 (decodeUInt .little [b0])) !=
            BitVec.ofNat 128 (decodeUInt .little [b0])) then Except.error FaultKind.unsupported
          else Except.ok (Val.scalar ⟨.i8, false,
            truncateBits .i8 (BitVec.ofNat 128 (decodeUInt .little [b0]))⟩)) with
        | Except.ok v => Except.ok (some v)
        | Except.error k => Except.error k) = _
      rw [ite_bool_false hBne]
    exact ⟨_, hDec, checkValV2_scalar_of_trunc .i8 false _ (truncateBits_idem .i8 _)⟩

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
    have hTrunc := truncateBits_i64_of_lt (decodeUInt_little_eight_lt b0 b1 b2 b3 b4 b5 b6 b7)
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

/-- Invert `sliceFromRawPartsCheck` for a non-empty integer slice (`idx < len`). -/
private theorem sliceFromRawPartsCheck_nonempty_inv
    (cm : CallerMemory) (elemSize elemAlignLog2 : Nat) (pv : PtrVal) (len : UInt64)
    (hElemPos : 0 < elemSize)
    (hLenPos : 0 < len.toNat)
    (hCheck : sliceFromRawPartsCheck (entryMemoryWithCaller cm) false elemSize elemAlignLog2 pv len =
      .ok (.slicePtr pv len)) :
    ∃ (aid : AllocId) (a : Allocation),
      pv.allocId = some aid ∧
      findAllocation aid cm.allocations = some a ∧
      a.live = true ∧
      isInBounds a pv.offsetBytes.toNat (len.toNat * elemSize) = true ∧
      isAligned a pv.offsetBytes.toNat elemAlignLog2 = true ∧
      isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take (len.toNat * elemSize)) = true := by
  have hTotPos : 0 < len.toNat * elemSize := Nat.mul_pos hLenPos hElemPos
  have hTotNe0 : Nat.beq (len.toNat * elemSize) 0 = false := by
    cases hZ : len.toNat * elemSize with
    | zero => rw [hZ] at hTotPos; cases hTotPos
    | succ _ => rfl
  unfold sliceFromRawPartsCheck at hCheck
  dsimp only at hCheck
  cases hRaw : sliceRefRawCheck (entryMemoryWithCaller cm) false elemSize elemAlignLog2 pv len with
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
        rw [hMax] at hRaw; dsimp only at hRaw
        have hBl : Nat.blt 0 (len.toNat * elemSize) = true := nat_blt_of_lt hTotPos
        rw [hBl] at hRaw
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
                rw [hLive, hBnd, hAln] at hRaw
                cases hRaw
                dsimp only at hCheck
                cases hInit : isSliceAllInit ((a.bytes.drop pv.offsetBytes.toNat).take (len.toNat * elemSize)) with
                | false => rw [hInit] at hCheck; cases hCheck
                | true => exact ⟨aid, a, rfl, hFind, hLive, hBnd, hAln, hInit⟩

private theorem refValidInMem_slice_int (m : MemoryState) (w : IntWidth) (pv : PtrVal) (len : UInt64)
    (h : refValidInMem m .shared (.slice (.int w false)) (.slicePtr pv len) = .ok ()) :
    ∃ v, sliceFromRawPartsCheck m false (intLayout w).size (intLayout w).alignLog2 pv len = .ok v := by
  unfold refValidInMem at h
  dsimp only at h
  rw [show (!isSizedNoRefV2Ty (.int w false) && !isOwnedDataTyV2 (.int w false)) = false from by cases w <;> rfl] at h
  rw [ite_eq_right Bool.false_ne_true] at h
  rw [show layoutOfTyV2 (.int w false) = some (intLayout w) from rfl] at h
  dsimp only at h
  rw [show Mutability.beq .shared .mut = false from rfl] at h
  cases hSC : sliceFromRawPartsCheck m false (intLayout w).size (intLayout w).alignLog2 pv len with
  | error k => rw [hSC] at h; cases h
  | ok v => exact ⟨v, rfl⟩

private theorem entryMemoryForArgsV2_slice_eq (cm : CallerMemory) (body : Body)
    (w : IntWidth) (pv : PtrVal) (len : UInt64) (idxSv : ScalarVal)
    (hRef : refValidInMem (entryMemoryWithCaller cm) .shared (.slice (.int w false)) (.slicePtr pv len) = .ok ()) :
    entryMemoryForArgsV2 cm ((body.locals.drop 1).take body.argumentCount)
      [.slicePtr pv len, .scalar idxSv] = entryMemoryWithCaller cm := by
  apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
  dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
  cases hAid : pv.allocId with
  | none =>
    dsimp only [Option.getD, entryMemoryWithCaller]
    rw [nat_max_zero 0, nat_max_zero 0]
    exact Nat.le_trans (Nat.succ_le_succ (Nat.zero_le _)) (nat_le_max_right _ _)
  | some aid =>
    dsimp only [Option.getD]
    rw [nat_max_zero 0, nat_max_zero aid]
    let ⟨_, hSC⟩ := refValidInMem_slice_int (entryMemoryWithCaller cm) w pv len hRef
    unfold sliceFromRawPartsCheck at hSC
    cases hSR : sliceRefRawCheck (entryMemoryWithCaller cm) false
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

private theorem isAligned_add_mul8 (a : Allocation) (off idx : Nat)
    (hAlign : isAligned a off 3 = true) :
    isAligned a (off + idx * 8) 3 = true := by
  unfold isAligned at hAlign ⊢
  let ⟨hA, hM⟩ := bool_and_true_inv hAlign
  rw [hA]
  have hMod : off % 8 = 0 := eq_of_beq hM
  have hEq : (off + idx * 8) % 8 = 0 := by
    rw [Nat.add_mul_mod_self_right, hMod]
  have hBeq : Nat.beq ((off + idx * 8) % 8) 0 = true := beq_iff_eq.mpr hEq
  exact hBeq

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
    have h1 : idx + 1 ≤ len := hLt
    have h2 : (idx + 1) * elemSize ≤ len * elemSize := Nat.mul_le_mul_right elemSize h1
    rw [Nat.succ_mul] at h2
    exact h2
  have hTot : off + idx * elemSize + elemSize ≤ a.bytes.length := by
    rw [Nat.add_assoc]
    exact Nat.le_trans (Nat.add_le_add_left hStep off) hLe
  exact Nat.ble_eq_true_of_le hTot

-- ============================================================================
-- Body 0: `bitpacked_set_bit_in_place(word: &mut u64, bit: u32) -> bool`
-- ============================================================================

private theorem body0_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_0 q) :
    WellFormedV2 (entryProgForBody Captured.program 0) q ∧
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
    let ⟨v0, v1, hArgsEq, hChk0, hChk1⟩ := checkArgsMatchV2_pair_inv hArgsMatch
    let ⟨pv, hV0, hPvW⟩ := checkValV2_ref_u64_inv hChk0
    let ⟨bitSv, hV1, hBitW, hBitS, hBitT⟩ := checkValV2_int_inv hChk1
    subst hArgsEq hV0 hV1
    have hRefOk : refValidInMem (entryMemoryWithCaller cm) .mut (.int .i64 false) (.ptr pv) = .ok () := by
      change refsValidInMemList (entryMemoryWithCaller cm)
        [.ref .mut (.int .i64 false), .int .i32 false] [.ptr pv, .scalar bitSv] = true at hRefs
      dsimp only [refsValidInMemList, refsValidInMem] at hRefs
      cases hR : refValidInMem (entryMemoryWithCaller cm) .mut (.int .i64 false) (.ptr pv) with
      | error k => rw [hR] at hRefs; cases hRefs
      | ok u => cases u; rfl
    let ⟨aid, a, oldSv, hAid, hFind, hLive, hMut, hBounds, hAlign, hLoad, hOldW, hOldS, hOldT⟩ :=
      refValid_mut_u64_inv cm pv hRefOk
    have hEntryEq :
        entryMemoryForArgsV2 cm
          ((Captured.body_0.locals.drop 1).take Captured.body_0.argumentCount)
          [.ptr pv, .scalar bitSv] = entryMemoryWithCaller cm := by
      apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
      dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
      rw [hAid]; dsimp only [Option.getD]
      rw [nat_max_zero 0, nat_max_zero aid]
      exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
    let p0 := entryProgForBody Captured.program 0
    let m0 := entryMemoryWithCaller cm
    let l0 : List LocalSlot :=
      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
       .dead, .dead, .dead, .dead]
    let l1 : List LocalSlot :=
      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
       .immediate none, .dead, .dead, .dead]
    let l2 : List LocalSlot :=
      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
       .immediate none, .immediate none, .dead, .dead]
    let l3 : List LocalSlot :=
      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
       .immediate none, .immediate (some (.scalar bitSv)), .dead, .dead]
    have hStep0 : initStateV2 p0 ⟨[.ptr pv, .scalar bitSv], cm⟩ =
        .ok (stateV2 (frameV2 0 0 0 l0) cm m0) := by
      dsimp only [m0]; rw [← hEntryEq]
      exact initStateV2_ok_of (p := p0) (q := ⟨[.ptr pv, .scalar bitSv], cm⟩)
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
    have hDecBit : decodeScalar bitSv = Int.ofNat bitSv.bits.toNat := by
      apply decodeScalar_unsigned bitSv hBitS
      rw [hBitW]; exact hBitT
    have hEvalLt : evalBinOp .lt (.scalar bitSv) (.scalar ⟨.i32, false, BitVec.ofNat 128 64⟩) =
        .ok (.bool (Nat.blt bitSv.bits.toNat 64)) := by
      unfold evalBinOp; dsimp only
      rw [show BinOp.lt.isShift = false from rfl, if_bool_false,
          hBitW, hBitS,
          show (!(IntWidth.beq .i32 .i32 && (false == false))) = false from rfl,
          if_bool_false, hDecBit]
      have hDec64 : decodeScalar ⟨.i32, false, BitVec.ofNat 128 64⟩ = Int.ofNat 64 := rfl
      rw [hDec64, decide_int_ofNat_lt]
    let cmpB := Nat.blt bitSv.bits.toNat 64
    let l4 : List LocalSlot :=
      [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
       .immediate (some (.bool cmpB)), .immediate none, .dead, .dead]
    have hStep4 : evalStepV2 p0 (stateV2 (frameV2 0 0 3 l3) cm m0) =
        .step (stateV2 (frameV2 0 0 4 l4) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l2) rfl rfl rfl)
      unfold evalRvalueV2; dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_0.locals l3 m0 (.move ⟨4, []⟩) = .ok (.scalar bitSv, l2, m0) from rfl]
      dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_0.locals l2 m0 (.constant ⟨.int .i32 false, .scalar (BitVec.ofNat 128 64)⟩) =
            .ok (.scalar ⟨.i32, false, BitVec.ofNat 128 64⟩, l2, m0) from rfl]
      dsimp only
      rw [hEvalLt]
    cases hCmp : Nat.blt bitSv.bits.toNat 64 with
    | false =>
      have hCmpEq : cmpB = false := hCmp
      let l5 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .immediate none, .dead, .dead]
      let l6 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .dead, .dead]
      let l7 : List LocalSlot :=
        [.immediate (some (.bool false)), .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .dead, .dead]
      let l8 : List LocalSlot :=
        [.immediate (some (.bool false)), .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .dead, .dead, .dead, .dead]
      have hStep5 : evalStepV2 p0 (stateV2 (frameV2 0 0 4 l4) cm m0) =
          .step (stateV2 (frameV2 0 2 0 l5) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2
        dsimp only [l4, cmpB]
        rw [hCmp]; rfl
      have hStep6 : evalStepV2 p0 (stateV2 (frameV2 0 2 0 l5) cm m0) =
          .step (stateV2 (frameV2 0 2 1 l6) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep7 : evalStepV2 p0 (stateV2 (frameV2 0 2 1 l6) cm m0) =
          .step (stateV2 (frameV2 0 2 2 l7) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l6) rfl rfl rfl)
      have hStep8 : evalStepV2 p0 (stateV2 (frameV2 0 2 2 l7) cm m0) =
          .step (stateV2 (frameV2 0 3 0 l7) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep9 : evalStepV2 p0 (stateV2 (frameV2 0 3 0 l7) cm m0) =
          .step (stateV2 (frameV2 0 3 1 l8) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep10 : evalStepV2 p0 (stateV2 (frameV2 0 3 1 l8) cm m0) =
          .done (.returned ⟨.bool false, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.bool false, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_done hStep10 rfl))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; exact hRes.2
    | true =>
      have hCmpEq : cmpB = true := hCmp
      let shlAmt := intEmod (Int.ofNat bitSv.bits.toNat) (Int.ofNat IntWidth.i64.bitWidth)
      let shlRes := intShiftLeft (Int.ofNat 1) shlAmt.toNat
      let maskBits := truncateBits .i64 (bvOfInt 128 shlRes)
      let maskSv : ScalarVal := ⟨.i64, false, maskBits⟩
      have hEvalShl : evalBinOp .shl (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) (.scalar bitSv) =
          .ok (.scalar maskSv) := by
        unfold evalBinOp evalShiftOp; dsimp only
        rw [show BinOp.shl.isShift = true from rfl, if_bool_true, hDecBit]
        have hDec1 : decodeScalar ⟨.i64, false, BitVec.ofNat 128 1⟩ = Int.ofNat 1 := rfl
        rw [hDec1]
        unfold truncateScalar
        rw [if_bool_false]
        dsimp only [shlAmt, shlRes, maskBits, maskSv]
        rw [show BinOp.shl.isUnchecked = false from rfl, Bool.and_false, if_bool_false]
      have hChkMask : checkValV2 (.scalar maskSv) (.int .i64 false) = true :=
        checkValV2_scalar_of_trunc .i64 false maskBits (truncateBits_idem .i64 _)
      let newBits := truncateBits .i64 (bvOr (truncateBits .i64 oldSv.bits) (truncateBits .i64 maskBits))
      let newSv : ScalarVal := ⟨.i64, false, newBits⟩
      have hEvalOr : evalBinOp .bitOr (.scalar oldSv) (.scalar maskSv) = .ok (.scalar newSv) := by
        unfold evalBinOp
        dsimp only [BinOp.isShift]
        rw [hOldW, hOldS]; rfl
      have hChkNew : checkValV2 (.scalar newSv) (.int .i64 false) = true :=
        checkValV2_scalar_of_trunc .i64 false newBits (truncateBits_idem .i64 _)
      let ⟨m', hStore⟩ := storeU64_ok cm pv aid a newSv hChkNew hFind hLive hMut hBounds hAlign
      let l5 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .immediate none, .dead, .dead]
      let l6 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .dead, .dead]
      let l7 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate none, .dead]
      let l8 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate none, .immediate none]
      let l9 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate none, .immediate (some (.scalar bitSv))]
      let l10 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate (some (.scalar maskSv)), .immediate none]
      let l11 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate (some (.scalar maskSv)), .dead]
      let l12 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .immediate none, .dead]
      let l13 : List LocalSlot :=
        [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .dead, .dead]
      let l14 : List LocalSlot :=
        [.immediate (some (.bool true)), .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .immediate none, .dead, .dead, .dead]
      let l15 : List LocalSlot :=
        [.immediate (some (.bool true)), .immediate (some (.ptr pv)), .immediate (some (.scalar bitSv)),
         .dead, .dead, .dead, .dead]
      have hStep5 : evalStepV2 p0 (stateV2 (frameV2 0 0 4 l4) cm m0) =
          .step (stateV2 (frameV2 0 1 0 l5) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2
        dsimp only [l4, cmpB]
        rw [hCmp]; rfl
      have hStep6 : evalStepV2 p0 (stateV2 (frameV2 0 1 0 l5) cm m0) =
          .step (stateV2 (frameV2 0 1 1 l6) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep7 : evalStepV2 p0 (stateV2 (frameV2 0 1 1 l6) cm m0) =
          .step (stateV2 (frameV2 0 1 2 l7) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep8 : evalStepV2 p0 (stateV2 (frameV2 0 1 2 l7) cm m0) =
          .step (stateV2 (frameV2 0 1 3 l8) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep9 : evalStepV2 p0 (stateV2 (frameV2 0 1 3 l8) cm m0) =
          .step (stateV2 (frameV2 0 1 4 l9) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l8) hChk1 rfl rfl)
      have hStep10 : evalStepV2 p0 (stateV2 (frameV2 0 1 4 l9) cm m0) =
          .step (stateV2 (frameV2 0 1 5 l10) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l8) hChkMask rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_0.locals l9 m0 (.constant ⟨.int .i64 false, .scalar (BitVec.ofNat 128 1)⟩) =
              .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩, l9, m0) from rfl]
        dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_0.locals l9 m0 (.move ⟨6, []⟩) = .ok (.scalar bitSv, l8, m0) from rfl]
        dsimp only
        rw [hEvalShl]
      have hStep11 : evalStepV2 p0 (stateV2 (frameV2 0 1 5 l10) cm m0) =
          .step (stateV2 (frameV2 0 1 6 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hReadWord : readPlaceV2 Captured.body_0.locals l11 m0 false ⟨1, [.deref]⟩ =
          .ok (.int .i64 false, some (.scalar oldSv), l11, m0) := by
        unfold readPlaceV2
        change (match pv.allocId with
          | none => _
          | some aid =>
            match loadIndirectV2 m0 (.int .i64 false) ⟨aid, pv.offsetBytes.toNat⟩ with
            | Except.error k => Except.error k
            | Except.ok optVal => Except.ok (MirTy.int IntWidth.i64 false, optVal, l11, m0)) = _
        rw [hAid]; dsimp only; rw [hLoad]
      have hStep12 : evalStepV2 p0 (stateV2 (frameV2 0 1 6 l11) cm m0) =
          .step (stateV2 (frameV2 0 1 7 l12) cm m') := by
        refine (evalStepV2_stmt rfl rfl rfl).trans ?_
        unfold evalStatementV2
        dsimp only
        rw [show placeStaticTyV2 Captured.body_0.locals ⟨1, [.deref]⟩ = some (.int .i64 false) from rfl]
        dsimp only
        rw [show resolvePlaceDestV2 Captured.body_0.locals l11 m0 ⟨1, [.deref]⟩ (.int .i64 false) =
              .ok (.deref (.int .i64 false) ⟨8, 3⟩ pv) from rfl]
        dsimp only
        have hRv : evalRvalueV2 Captured.body_0.locals l11 m0 (.int .i64 false)
            (.binaryOp .bitOr (.copy ⟨1, [.deref]⟩) (.move ⟨5, []⟩)) Captured.body_0.vtables =
            .ok (.scalar newSv, l12, m0) := by
          unfold evalRvalueV2; dsimp only
          have hOp1 : evalPrimitiveOperandV2 Captured.body_0.locals l11 m0 (.copy ⟨1, [.deref]⟩) =
              .ok (.scalar oldSv, l11, m0) := by
            unfold evalPrimitiveOperandV2 evalOperandToSlotV2; dsimp only; rw [hReadWord]; rfl
          rw [hOp1]; dsimp only
          rw [show evalPrimitiveOperandV2 Captured.body_0.locals l11 m0 (.move ⟨5, []⟩) = .ok (.scalar maskSv, l12, m0) from rfl]
          dsimp only
          rw [hEvalOr]
        rw [hRv]; dsimp only
        rw [writePlaceDestV2_deref_u64_ok hChkNew hAid hFind hLive hMut hStore]
        dsimp only; rfl
      have hStep13 : evalStepV2 p0 (stateV2 (frameV2 0 1 7 l12) cm m') =
          .step (stateV2 (frameV2 0 1 8 l13) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p0 (stateV2 (frameV2 0 1 8 l13) cm m') =
          .step (stateV2 (frameV2 0 1 9 l14) cm m') :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) rfl rfl rfl)
      have hStep15 : evalStepV2 p0 (stateV2 (frameV2 0 1 9 l14) cm m') =
          .step (stateV2 (frameV2 0 3 0 l14) cm m') :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p0 (stateV2 (frameV2 0 3 0 l14) cm m') =
          .step (stateV2 (frameV2 0 3 1 l15) cm m') :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep17 : evalStepV2 p0 (stateV2 (frameV2 0 3 1 l15) cm m') =
          .done (.returned ⟨.bool true, extractReturnMemoryV2 cm m' []⟩) := by
        rfl
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_step hStep16 (runsV2_done hStep17 rfl)))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; rw [hAid]
      exact ⟨oldSv, maskSv, newSv, m', hLoad, hEvalShl, hEvalOr, hStore, hRes.2⟩

-- ============================================================================
-- Body 1: `bitpacked_clear_lowest_bit_in_place(rem: &mut u64) -> bool`
-- ============================================================================

private theorem body1_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_1 q) :
    WellFormedV2 (entryProgForBody Captured.program 1) q ∧
    match q.args with
    | [.ptr pv] =>
      match pv.allocId with
      | none => False
      | some aid =>
        ∃ (oldSv : ScalarVal),
          loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
            ⟨aid, pv.offsetBytes.toNat⟩ = .ok (some (.scalar oldSv)) ∧
          if Nat.beq oldSv.bits.toNat 0 then
            BehaviorV2 (entryProgForBody Captured.program 1) q
              (TerminalOut.returned ⟨.bool false, q.callerMem⟩)
          else
            ∃ (subSv newSv : ScalarVal) (m' : MemoryState),
              evalBinOp .sub (.scalar oldSv)
                (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) = .ok (.scalar subSv) ∧
              evalBinOp .bitAnd (.scalar oldSv) (.scalar subSv) = .ok (.scalar newSv) ∧
              storeIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
                ⟨aid, pv.offsetBytes.toNat⟩ (.scalar newSv) = .ok m' ∧
              BehaviorV2 (entryProgForBody Captured.program 1) q
                (TerminalOut.returned ⟨.bool true, extractReturnMemoryV2 q.callerMem m' []⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    have hArgsMatch' : checkArgsMatchV2 args [.ref .mut (.int .i64 false)] = true := hArgsMatch
    cases args with
    | nil => unfold checkArgsMatchV2 at hArgsMatch'; cases hArgsMatch'
    | cons a0 rest =>
      cases rest with
      | cons _ _ =>
        unfold checkArgsMatchV2 at hArgsMatch'
        cases h1 : checkValV2 a0 (.ref .mut (.int .i64 false)) <;> rw [h1] at hArgsMatch' <;> cases hArgsMatch'
      | nil =>
        have hChk0 : checkValV2 a0 (.ref .mut (.int .i64 false)) = true := by
          dsimp only [checkArgsMatchV2] at hArgsMatch'
          exact (bool_and_true_inv hArgsMatch').1
        let ⟨pv, hV0, hPvW⟩ := checkValV2_ref_u64_inv hChk0
        subst hV0
        have hRefOk : refValidInMem (entryMemoryWithCaller cm) .mut (.int .i64 false) (.ptr pv) = .ok () := by
          change refsValidInMemList (entryMemoryWithCaller cm)
            [.ref .mut (.int .i64 false)] [.ptr pv] = true at hRefs
          dsimp only [refsValidInMemList, refsValidInMem] at hRefs
          cases hR : refValidInMem (entryMemoryWithCaller cm) .mut (.int .i64 false) (.ptr pv) with
          | error k => rw [hR] at hRefs; cases hRefs
          | ok u => cases u; rfl
        let ⟨aid, a, oldSv, hAid, hFind, hLive, hMut, hBounds, hAlign, hLoad, hOldW, hOldS, hOldT⟩ :=
          refValid_mut_u64_inv cm pv hRefOk
        have hChkOld : checkValV2 (.scalar oldSv) (.int .i64 false) = true := by
          have := checkValV2_scalar_of_trunc .i64 false oldSv.bits hOldT
          cases oldSv with
          | mk w s b =>
            dsimp only at hOldW hOldS hOldT
            subst hOldW hOldS
            exact this
        have hEntryEq :
            entryMemoryForArgsV2 cm
              ((Captured.body_1.locals.drop 1).take Captured.body_1.argumentCount)
              [.ptr pv] = entryMemoryWithCaller cm := by
          apply entryMemoryForArgsV2_eq_entryMemoryWithCaller
          dsimp only [maxValPtrAllocIdList, maxValPtrAllocId]
          rw [hAid]; dsimp only [Option.getD]
          rw [nat_max_zero aid]
          exact entryMemoryWithCaller_nextAllocId_ge_succ hFind
        let p1 := entryProgForBody Captured.program 1
        let m0 := entryMemoryWithCaller cm
        let l0 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .dead, .dead, .dead, .dead, .dead, .dead]
        let l1 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate none, .dead, .dead, .dead, .dead, .dead]
        let l2 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)), .dead, .dead, .dead, .dead, .dead]
        let l3 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)), .immediate none, .dead, .dead, .dead, .dead]
        let l4 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)), .immediate none, .immediate none, .dead, .dead, .dead]
        let l5 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)), .immediate none, .immediate (some (.scalar oldSv)), .dead, .dead, .dead]
        have hStep0 : initStateV2 p1 ⟨[.ptr pv], cm⟩ =
            .ok (stateV2 (frameV2 1 0 0 l0) cm m0) := by
          dsimp only [m0]; rw [← hEntryEq]
          exact initStateV2_ok_of (p := p1) (q := ⟨[.ptr pv], cm⟩)
            (body := Captured.body_1)
            rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
            hArgsMatch hRefs hDisj
        have hStep1 : evalStepV2 p1 (stateV2 (frameV2 1 0 0 l0) cm m0) =
            .step (stateV2 (frameV2 1 0 1 l1) cm m0) :=
          evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
        have hReadWord : readPlaceV2 Captured.body_1.locals l1 m0 false ⟨1, [.deref]⟩ =
            .ok (.int .i64 false, some (.scalar oldSv), l1, m0) := by
          unfold readPlaceV2
          change (match pv.allocId with
            | none => _
            | some aid =>
              match loadIndirectV2 m0 (.int .i64 false) ⟨aid, pv.offsetBytes.toNat⟩ with
              | Except.error k => Except.error k
              | Except.ok optVal => Except.ok (MirTy.int IntWidth.i64 false, optVal, l1, m0)) = _
          rw [hAid]; dsimp only; rw [hLoad]
        have hStep2 : evalStepV2 p1 (stateV2 (frameV2 1 0 1 l1) cm m0) =
            .step (stateV2 (frameV2 1 0 2 l2) cm m0) := by
          refine evalStepV2_assign_local rfl rfl rfl rfl ?_
            (writePlaceDestV2_immediate_ok (locals := l1) hChkOld rfl rfl)
          unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadWord]; rfl
        have hStep3 : evalStepV2 p1 (stateV2 (frameV2 1 0 2 l2) cm m0) =
            .step (stateV2 (frameV2 1 0 3 l3) cm m0) :=
          evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
        have hStep4 : evalStepV2 p1 (stateV2 (frameV2 1 0 3 l3) cm m0) =
            .step (stateV2 (frameV2 1 0 4 l4) cm m0) :=
          evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
        have hStep5 : evalStepV2 p1 (stateV2 (frameV2 1 0 4 l4) cm m0) =
            .step (stateV2 (frameV2 1 0 5 l5) cm m0) :=
          evalStepV2_assign_local rfl rfl rfl rfl rfl
            (writePlaceDestV2_immediate_ok (locals := l4) hChkOld rfl rfl)
        have hDecOld : decodeScalar oldSv = Int.ofNat oldSv.bits.toNat := by
          apply decodeScalar_unsigned oldSv hOldS
          rw [hOldW]; exact hOldT
        have hEvalEq0 : evalBinOp .eq (.scalar oldSv) (.scalar ⟨.i64, false, BitVec.ofNat 128 0⟩) =
            .ok (.bool (Nat.beq oldSv.bits.toNat 0)) := by
          unfold evalBinOp; dsimp only
          rw [show BinOp.eq.isShift = false from rfl, if_bool_false,
              hOldW, hOldS,
              show (!(IntWidth.beq .i64 .i64 && (false == false))) = false from rfl,
              if_bool_false, hDecOld]
          have hDec0 : decodeScalar ⟨.i64, false, BitVec.ofNat 128 0⟩ = Int.ofNat 0 := rfl
          rw [hDec0]
          cases hZ : oldSv.bits.toNat with
          | zero => rfl
          | succ _ => rfl
        let isZero := Nat.beq oldSv.bits.toNat 0
        let l6 : List LocalSlot :=
          [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
           .immediate (some (.bool isZero)), .immediate none, .dead, .dead, .dead]
        have hStep6 : evalStepV2 p1 (stateV2 (frameV2 1 0 5 l5) cm m0) =
            .step (stateV2 (frameV2 1 0 6 l6) cm m0) := by
          refine evalStepV2_assign_local rfl rfl rfl rfl ?_
            (writePlaceDestV2_immediate_ok (locals := l4) rfl rfl rfl)
          unfold evalRvalueV2; dsimp only
          rw [show evalPrimitiveOperandV2 Captured.body_1.locals l5 m0 (.move ⟨4, []⟩) = .ok (.scalar oldSv, l4, m0) from rfl]
          dsimp only
          rw [show evalPrimitiveOperandV2 Captured.body_1.locals l4 m0 (.constant ⟨.int .i64 false, .scalar (BitVec.ofNat 128 0)⟩) =
                .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 0⟩, l4, m0) from rfl]
          dsimp only
          rw [hEvalEq0]
        cases hIsZ : Nat.beq oldSv.bits.toNat 0 with
        | true =>
          have hZEq : isZero = true := hIsZ
          let l7 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .immediate none, .dead, .dead, .dead]
          let l8 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .dead, .dead, .dead]
          let l9 : List LocalSlot :=
            [.immediate (some (.bool false)), .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .dead, .dead, .dead]
          let l10 : List LocalSlot :=
            [.immediate (some (.bool false)), .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .dead, .dead, .dead, .dead, .dead]
          let l11 : List LocalSlot :=
            [.immediate (some (.bool false)), .immediate (some (.ptr pv)), .dead,
             .dead, .dead, .dead, .dead, .dead]
          have hStep7 : evalStepV2 p1 (stateV2 (frameV2 1 0 6 l6) cm m0) =
              .step (stateV2 (frameV2 1 1 0 l7) cm m0) := by
            refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
            unfold evalTerminatorV2; dsimp only [l6, isZero]; rw [hIsZ]; rfl
          have hStep8 : evalStepV2 p1 (stateV2 (frameV2 1 1 0 l7) cm m0) =
              .step (stateV2 (frameV2 1 1 1 l8) cm m0) :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep9 : evalStepV2 p1 (stateV2 (frameV2 1 1 1 l8) cm m0) =
              .step (stateV2 (frameV2 1 1 2 l9) cm m0) :=
            evalStepV2_assign_local rfl rfl rfl rfl rfl
              (writePlaceDestV2_immediate_ok (locals := l8) rfl rfl rfl)
          have hStep10 : evalStepV2 p1 (stateV2 (frameV2 1 1 2 l9) cm m0) =
              .step (stateV2 (frameV2 1 3 0 l9) cm m0) :=
            evalStepV2_goto rfl rfl rfl rfl rfl
          have hStep11 : evalStepV2 p1 (stateV2 (frameV2 1 3 0 l9) cm m0) =
              .step (stateV2 (frameV2 1 3 1 l10) cm m0) :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep12 : evalStepV2 p1 (stateV2 (frameV2 1 3 1 l10) cm m0) =
              .step (stateV2 (frameV2 1 3 2 l11) cm m0) :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep13 : evalStepV2 p1 (stateV2 (frameV2 1 3 2 l11) cm m0) =
              .done (.returned ⟨.bool false, cm⟩) := by
            change StepResult.done (TerminalOut.returned
              ⟨.bool false, extractReturnMemoryV2 cm m0 _⟩) = _
            rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
          have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
            (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
              (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
                (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
                  (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                    (runsV2_done hStep13 rfl)))))))))))))
          refine ⟨hRes.1, ?_⟩
          dsimp only; rw [hAid]
          exact ⟨oldSv, hLoad, by rw [hIsZ]; exact hRes.2⟩
        | false =>
          have hZEq : isZero = false := hIsZ
          let subBits := truncateBits .i64 (bvOfInt 128 (Int.ofNat oldSv.bits.toNat - Int.ofNat 1))
          let subSv : ScalarVal := ⟨.i64, false, subBits⟩
          have hEvalSub : evalBinOp .sub (.scalar oldSv) (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) =
              .ok (.scalar subSv) := by
            unfold evalBinOp evalArithOp; dsimp only
            rw [show BinOp.sub.isShift = false from rfl, if_bool_false,
                hOldW, hOldS,
                show (!(IntWidth.beq .i64 .i64 && (false == false))) = false from rfl,
                if_bool_false]
            rw [show (false && _) = false from rfl, if_bool_false,
                show (false && _) = false from rfl, if_bool_false]
            rw [hDecOld]
            have hDec1 : decodeScalar ⟨.i64, false, BitVec.ofNat 128 1⟩ = Int.ofNat 1 := rfl
            rw [hDec1]
            unfold truncateScalar
            rw [if_bool_false]
            dsimp only [subBits, subSv]
            rw [show BinOp.sub.isUnchecked = false from rfl, Bool.and_false,
                if_bool_false,
                show BinOp.sub.isOverflowing = false from rfl,
                if_bool_false,
                show (false && _) = false from rfl, if_bool_false]
          have hChkSub : checkValV2 (.scalar subSv) (.int .i64 false) = true :=
            checkValV2_scalar_of_trunc .i64 false subBits (truncateBits_idem .i64 _)
          let newBits := truncateBits .i64 (bvAnd (truncateBits .i64 oldSv.bits) (truncateBits .i64 subBits))
          let newSv : ScalarVal := ⟨.i64, false, newBits⟩
          have hEvalAnd : evalBinOp .bitAnd (.scalar oldSv) (.scalar subSv) = .ok (.scalar newSv) := by
            unfold evalBinOp
            dsimp only [BinOp.isShift]
            rw [hOldW, hOldS]; rfl
          have hChkNew : checkValV2 (.scalar newSv) (.int .i64 false) = true :=
            checkValV2_scalar_of_trunc .i64 false newBits (truncateBits_idem .i64 _)
          let ⟨m', hStore⟩ := storeU64_ok cm pv aid a newSv hChkNew hFind hLive hMut hBounds hAlign
          let l7 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .immediate none, .dead, .dead, .dead]
          let l8 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .dead, .dead, .dead]
          let l9 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate none, .dead, .dead]
          let l10 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .dead, .dead]
          let l11 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .immediate none, .dead]
          let l12 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .immediate none, .immediate none]
          let l13 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .immediate none, .immediate (some (.scalar oldSv))]
          let l14 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .immediate (some (.scalar subSv)), .immediate none]
          let l15 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate (some (.scalar oldSv)), .immediate (some (.scalar subSv)), .dead]
          let l16 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate none, .immediate none, .dead]
          let l17 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .immediate none, .dead, .dead]
          let l18 : List LocalSlot :=
            [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .dead, .dead, .dead]
          let l19 : List LocalSlot :=
            [.immediate (some (.bool true)), .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .immediate none, .dead, .dead, .dead, .dead]
          let l20 : List LocalSlot :=
            [.immediate (some (.bool true)), .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
             .dead, .dead, .dead, .dead, .dead]
          let l21 : List LocalSlot :=
            [.immediate (some (.bool true)), .immediate (some (.ptr pv)), .dead,
             .dead, .dead, .dead, .dead, .dead]
          have hStep7 : evalStepV2 p1 (stateV2 (frameV2 1 0 6 l6) cm m0) =
              .step (stateV2 (frameV2 1 2 0 l7) cm m0) := by
            refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
            unfold evalTerminatorV2; dsimp only [l6, isZero]; rw [hIsZ]; rfl
          have hStep8 : evalStepV2 p1 (stateV2 (frameV2 1 2 0 l7) cm m0) =
              .step (stateV2 (frameV2 1 2 1 l8) cm m0) :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep9 : evalStepV2 p1 (stateV2 (frameV2 1 2 1 l8) cm m0) =
              .step (stateV2 (frameV2 1 2 2 l9) cm m0) :=
            evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
          have hStep10 : evalStepV2 p1 (stateV2 (frameV2 1 2 2 l9) cm m0) =
              .step (stateV2 (frameV2 1 2 3 l10) cm m0) :=
            evalStepV2_assign_local rfl rfl rfl rfl rfl
              (writePlaceDestV2_immediate_ok (locals := l9) hChkOld rfl rfl)
          have hStep11 : evalStepV2 p1 (stateV2 (frameV2 1 2 3 l10) cm m0) =
              .step (stateV2 (frameV2 1 2 4 l11) cm m0) :=
            evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
          have hStep12 : evalStepV2 p1 (stateV2 (frameV2 1 2 4 l11) cm m0) =
              .step (stateV2 (frameV2 1 2 5 l12) cm m0) :=
            evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
          have hStep13 : evalStepV2 p1 (stateV2 (frameV2 1 2 5 l12) cm m0) =
              .step (stateV2 (frameV2 1 2 6 l13) cm m0) :=
            evalStepV2_assign_local rfl rfl rfl rfl rfl
              (writePlaceDestV2_immediate_ok (locals := l12) hChkOld rfl rfl)
          have hStep14 : evalStepV2 p1 (stateV2 (frameV2 1 2 6 l13) cm m0) =
              .step (stateV2 (frameV2 1 2 7 l14) cm m0) := by
            refine evalStepV2_assign_local rfl rfl rfl rfl ?_
              (writePlaceDestV2_immediate_ok (locals := l12) hChkSub rfl rfl)
            unfold evalRvalueV2; dsimp only
            rw [show evalPrimitiveOperandV2 Captured.body_1.locals l13 m0 (.move ⟨7, []⟩) = .ok (.scalar oldSv, l12, m0) from rfl]
            dsimp only
            rw [show evalPrimitiveOperandV2 Captured.body_1.locals l12 m0 (.constant ⟨.int .i64 false, .scalar (BitVec.ofNat 128 1)⟩) =
                  .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩, l12, m0) from rfl]
            dsimp only
            rw [hEvalSub]
          have hStep15 : evalStepV2 p1 (stateV2 (frameV2 1 2 7 l14) cm m0) =
              .step (stateV2 (frameV2 1 2 8 l15) cm m0) :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep16 : evalStepV2 p1 (stateV2 (frameV2 1 2 8 l15) cm m0) =
              .step (stateV2 (frameV2 1 2 9 l16) cm m') := by
            refine (evalStepV2_stmt rfl rfl rfl).trans ?_
            unfold evalStatementV2; dsimp only
            rw [show placeStaticTyV2 Captured.body_1.locals ⟨1, [.deref]⟩ = some (.int .i64 false) from rfl]
            dsimp only
            rw [show resolvePlaceDestV2 Captured.body_1.locals l15 m0 ⟨1, [.deref]⟩ (.int .i64 false) =
                  .ok (.deref (.int .i64 false) ⟨8, 3⟩ pv) from rfl]
            dsimp only
            have hRv : evalRvalueV2 Captured.body_1.locals l15 m0 (.int .i64 false)
                (.binaryOp .bitAnd (.move ⟨5, []⟩) (.move ⟨6, []⟩)) Captured.body_1.vtables =
                .ok (.scalar newSv, l16, m0) := by
              unfold evalRvalueV2; dsimp only
              rw [show evalPrimitiveOperandV2 Captured.body_1.locals l15 m0 (.move ⟨5, []⟩) =
                    .ok (.scalar oldSv, [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
                      .immediate none, .dead, .immediate none, .immediate (some (.scalar subSv)), .dead], m0) from rfl]
              dsimp only
              rw [show evalPrimitiveOperandV2 Captured.body_1.locals
                    [.immediate none, .immediate (some (.ptr pv)), .immediate (some (.scalar oldSv)),
                      .immediate none, .dead, .immediate none, .immediate (some (.scalar subSv)), .dead]
                    m0 (.move ⟨6, []⟩) = .ok (.scalar subSv, l16, m0) from rfl]
              dsimp only
              rw [hEvalAnd]
            rw [hRv]; dsimp only
            rw [writePlaceDestV2_deref_u64_ok hChkNew hAid hFind hLive hMut hStore]
            dsimp only; rfl
          have hStep17 : evalStepV2 p1 (stateV2 (frameV2 1 2 9 l16) cm m') =
              .step (stateV2 (frameV2 1 2 10 l17) cm m') :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep18 : evalStepV2 p1 (stateV2 (frameV2 1 2 10 l17) cm m') =
              .step (stateV2 (frameV2 1 2 11 l18) cm m') :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep19 : evalStepV2 p1 (stateV2 (frameV2 1 2 11 l18) cm m') =
              .step (stateV2 (frameV2 1 2 12 l19) cm m') :=
            evalStepV2_assign_local rfl rfl rfl rfl rfl
              (writePlaceDestV2_immediate_ok (locals := l18) rfl rfl rfl)
          have hStep20 : evalStepV2 p1 (stateV2 (frameV2 1 2 12 l19) cm m') =
              .step (stateV2 (frameV2 1 3 0 l19) cm m') :=
            evalStepV2_goto rfl rfl rfl rfl rfl
          have hStep21 : evalStepV2 p1 (stateV2 (frameV2 1 3 0 l19) cm m') =
              .step (stateV2 (frameV2 1 3 1 l20) cm m') :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep22 : evalStepV2 p1 (stateV2 (frameV2 1 3 1 l20) cm m') =
              .step (stateV2 (frameV2 1 3 2 l21) cm m') :=
            evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
          have hStep23 : evalStepV2 p1 (stateV2 (frameV2 1 3 2 l21) cm m') =
              .done (.returned ⟨.bool true, extractReturnMemoryV2 cm m' []⟩) := by
            rfl
          have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
            (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
              (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
                (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
                  (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                    (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                      (runsV2_step hStep16 (runsV2_step hStep17 (runsV2_step hStep18
                        (runsV2_step hStep19 (runsV2_step hStep20 (runsV2_step hStep21
                          (runsV2_step hStep22 (runsV2_done hStep23 rfl)))))))))))))))))))))))
          refine ⟨hRes.1, ?_⟩
          dsimp only; rw [hAid]
          exact ⟨oldSv, hLoad, by rw [hIsZ]; exact ⟨subSv, newSv, m', hEvalSub, hEvalAnd, hStore, hRes.2⟩⟩

-- ============================================================================
-- Body 2: `bitpacked_read_word_checked(words: &[u64], idx: usize) -> u64`
-- ============================================================================

private theorem body2_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_2 q) :
    WellFormedV2 (entryProgForBody Captured.program 2) q ∧
    match q.args with
    | [.slicePtr pv len, .scalar idxSv] =>
      if Nat.blt idxSv.bits.toNat len.toNat then
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i64 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat * 8⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody Captured.program 2) q
              (TerminalOut.returned ⟨v, q.callerMem⟩)
      else
        BehaviorV2 (entryProgForBody Captured.program 2) q
          (TerminalOut.returned ⟨.scalar ⟨.i64, false, BitVec.ofNat 128 0⟩, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, hArgsEq, hChk0, hChk1⟩ := checkArgsMatchV2_pair_inv hArgsMatch
    let ⟨pv, len, hV0, hPvW⟩ := checkValV2_ref_slice_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    subst hArgsEq hV0 hV1
    have hRefOk : refValidInMem (entryMemoryWithCaller cm) .shared
        (.slice (.int .i64 false)) (.slicePtr pv len) = .ok () := by
      change refsValidInMemList (entryMemoryWithCaller cm)
        [.ref .shared (.slice (.int .i64 false)), .int .isize false]
        [.slicePtr pv len, .scalar idxSv] = true at hRefs
      dsimp only [refsValidInMemList, refsValidInMem] at hRefs
      cases hR : refValidInMem (entryMemoryWithCaller cm) .shared
          (.slice (.int .i64 false)) (.slicePtr pv len) with
      | error k => rw [hR] at hRefs; cases hRefs
      | ok u => cases u; rfl
    have hEntryEq := entryMemoryForArgsV2_slice_eq cm Captured.body_2 .i64 pv len idxSv hRefOk
    let p2 := entryProgForBody Captured.program 2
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
    let l0 : List LocalSlot := [.immediate none, s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
    let l1 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
    let l2 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
    let l3 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .dead, .dead, .dead, .immediate none, .immediate none]
    let l4 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, .dead, .dead, .immediate none, .immediate none]
    let l5 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, .immediate none, .dead, .immediate none, .immediate none]
    let l6 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, s1, .dead, .immediate none, .immediate none]
    let l7 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate (some (.scalar lenSv)), .immediate none, .dead, .immediate none, .immediate none]
    let l8 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate (some (.scalar lenSv)), .dead, .dead, .immediate none, .immediate none]
    let l9 : List LocalSlot := [.immediate none, s1, s2, .immediate (some (.bool cmpB)), .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
    have hStep0 : initStateV2 p2 ⟨[.slicePtr pv len, .scalar idxSv], cm⟩ =
        .ok (stateV2 (frameV2 2 0 0 l0) cm m0) := by
      dsimp only [m0]; rw [← hEntryEq]
      exact initStateV2_ok_of (p := p2) (q := ⟨[.slicePtr pv len, .scalar idxSv], cm⟩)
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
        (writePlaceDestV2_immediate_ok (locals := l2) hChk1 rfl rfl)
    have hStep4 : evalStepV2 p2 (stateV2 (frameV2 2 0 3 l3) cm m0) =
        .step (stateV2 (frameV2 2 0 4 l4) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep5 : evalStepV2 p2 (stateV2 (frameV2 2 0 4 l4) cm m0) =
        .step (stateV2 (frameV2 2 0 5 l5) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep6 : evalStepV2 p2 (stateV2 (frameV2 2 0 5 l5) cm m0) =
        .step (stateV2 (frameV2 2 0 6 l6) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l5) hChk0 rfl rfl)
      exact evalRvalueV2_ref_deref_ok rfl rfl rfl hRefOk
    have hStep7 : evalStepV2 p2 (stateV2 (frameV2 2 0 6 l6) cm m0) =
        .step (stateV2 (frameV2 2 1 0 l7) cm m0) := by
      refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .scalar lenSv)
        rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
      · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
          execCoreCallWithMemOutcome execCoreCallOp
        dsimp only
        rw [show (!(MirTy.int .isize false).beq (.int .isize false)) = false from rfl,
            if_bool_false, hRefOk]
      · unfold writePlaceV2
        dsimp only [resolvePlaceDestV2]
        exact writePlaceDestV2_immediate_ok (locals := _) hChkLen rfl rfl
    have hStep8 : evalStepV2 p2 (stateV2 (frameV2 2 1 0 l7) cm m0) =
        .step (stateV2 (frameV2 2 1 1 l8) cm m0) :=
      evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
    let l8m : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate (some (.scalar lenSv)), .dead, .dead, .immediate none, .immediate none]
    let l8' : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
    have hStep9 : evalStepV2 p2 (stateV2 (frameV2 2 1 1 l8) cm m0) =
        .step (stateV2 (frameV2 2 1 2 l9) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l8') rfl rfl rfl)
      unfold evalRvalueV2; dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_2.locals l8 m0 (.move ⟨4, []⟩) = .ok (.scalar idxSv, l8m, m0) from rfl]
      dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_2.locals l8m m0 (.move ⟨5, []⟩) = .ok (.scalar lenSv, l8', m0) from rfl]
      dsimp only
      rw [hEvalLt]
    cases hCmp : Nat.blt idxSv.bits.toNat len.toNat with
    | false =>
      have hCmpEq : cmpB = false := hCmp
      let l10 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
      let l11 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
      let l12 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let z64 : ScalarVal := ⟨.i64, false, BitVec.ofNat 128 0⟩
      let l13 : List LocalSlot := [.immediate (some (.scalar z64)), s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let l14 : List LocalSlot := [.immediate (some (.scalar z64)), s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      have hStep10 : evalStepV2 p2 (stateV2 (frameV2 2 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 2 4 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p2 (stateV2 (frameV2 2 4 0 l10) cm m0) =
          .step (stateV2 (frameV2 2 4 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p2 (stateV2 (frameV2 2 4 1 l11) cm m0) =
          .step (stateV2 (frameV2 2 4 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p2 (stateV2 (frameV2 2 4 2 l12) cm m0) =
          .step (stateV2 (frameV2 2 4 3 l13) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l12) rfl rfl rfl)
      have hStep14 : evalStepV2 p2 (stateV2 (frameV2 2 4 3 l13) cm m0) =
          .step (stateV2 (frameV2 2 5 0 l13) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep15 : evalStepV2 p2 (stateV2 (frameV2 2 5 0 l13) cm m0) =
          .step (stateV2 (frameV2 2 5 1 l14) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p2 (stateV2 (frameV2 2 5 1 l14) cm m0) =
          .done (.returned ⟨.scalar z64, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.scalar z64, extractReturnMemoryV2 cm m0 _⟩) = _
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
      have hCmpEq : cmpB = true := hCmp
      have hIdxLt : idxSv.bits.toNat < len.toNat := nat_lt_of_blt hCmp
      have hLenPos : 0 < len.toNat := Nat.lt_of_le_of_lt (Nat.zero_le _) hIdxLt
      have hSliceChk : sliceFromRawPartsCheck m0 false 8 3 pv len = .ok (.slicePtr pv len) := by
        let ⟨v, hSC⟩ := refValidInMem_slice_int m0 .i64 pv len hRefOk
        dsimp only [intLayout] at hSC
        have hEq := hSC
        unfold sliceFromRawPartsCheck at hEq
        cases hSR : sliceRefRawCheck m0 false 8 3 pv len with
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
      let ⟨aid, a, hAid, hFind, hLive, hBndAll, hAlnBase, hInitAll⟩ :=
        sliceFromRawPartsCheck_nonempty_inv cm 8 3 pv len (by decide) hLenPos hSliceChk
      have hElemBnd : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 8 = true :=
        isInBounds_elem a pv.offsetBytes.toNat idxSv.bits.toNat len.toNat 8 hIdxLt hBndAll
      have hElemAln : isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) 3 = true :=
        isAligned_add_mul8 a pv.offsetBytes.toNat idxSv.bits.toNat hAlnBase
      have hSubLe : idxSv.bits.toNat * 8 + 8 ≤ len.toNat * 8 := by
        have h1 : (idxSv.bits.toNat + 1) * 8 ≤ len.toNat * 8 := Nat.mul_le_mul_right 8 hIdxLt
        rw [Nat.succ_mul] at h1; exact h1
      have hElemInit : isSliceAllInit ((a.bytes.drop (pv.offsetBytes.toNat + idxSv.bits.toNat * 8)).take 8) = true :=
        isSliceAllInit_subslice pv.offsetBytes.toNat (idxSv.bits.toNat * 8) 8 (len.toNat * 8) a.bytes hSubLe hInitAll
      let ⟨outSv, hLoad, hChkOut⟩ := loadU64_at_ok cm aid (pv.offsetBytes.toNat + idxSv.bits.toNat * 8) a
        hFind hLive hElemBnd hElemAln hElemInit
      let l10 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
      let l11 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
      let l12 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let l13 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none, .immediate none]
      let l14 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate none, .immediate none]
      let l15 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l16 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate (some (.bool true))]
      let l17 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l18 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l19 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate (some (.scalar lenSv)), .immediate none]
      let l20 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate (some (.scalar lenSv)), .immediate none]
      have hStep10 : evalStepV2 p2 (stateV2 (frameV2 2 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 2 2 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p2 (stateV2 (frameV2 2 2 0 l10) cm m0) =
          .step (stateV2 (frameV2 2 2 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p2 (stateV2 (frameV2 2 2 1 l11) cm m0) =
          .step (stateV2 (frameV2 2 2 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p2 (stateV2 (frameV2 2 2 2 l12) cm m0) =
          .step (stateV2 (frameV2 2 2 3 l13) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p2 (stateV2 (frameV2 2 2 3 l13) cm m0) =
          .step (stateV2 (frameV2 2 2 4 l14) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) hChk1 rfl rfl)
      have hStep15 : evalStepV2 p2 (stateV2 (frameV2 2 2 4 l14) cm m0) =
          .step (stateV2 (frameV2 2 2 5 l15) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l14) hChkLen rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalOperandToSlotV2 Captured.body_2.locals l14 m0 (.copy ⟨1, []⟩) =
              .ok (.ref .shared (.slice (.int .i64 false)), some (.slicePtr pv len), l14, m0) from rfl]
        dsimp only [lenSv]
        rw [show (!(MirTy.int IntWidth.isize false).beq (MirTy.int IntWidth.isize false)) = false from rfl,
            ite_eq_right Bool.false_ne_true, hRefOk]
      have hStep16 : evalStepV2 p2 (stateV2 (frameV2 2 2 5 l15) cm m0) =
          .step (stateV2 (frameV2 2 2 6 l16) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l15) rfl rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_2.locals l15 m0 (.copy ⟨7, []⟩) = .ok (.scalar idxSv, l15, m0) from rfl]
        dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_2.locals l15 m0 (.copy ⟨8, []⟩) = .ok (.scalar lenSv, l15, m0) from rfl]
        dsimp only
        rw [hEvalLt, hCmp]
      have hStep17 : evalStepV2 p2 (stateV2 (frameV2 2 2 6 l16) cm m0) =
          .step (stateV2 (frameV2 2 3 0 l17) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        rfl
      have hReadIdx : readPlaceV2 Captured.body_2.locals l17 m0 false ⟨1, [.deref, .index 7]⟩ =
          .ok (.int .i64 false, some (.scalar outSv), l17, m0) := by
        unfold readPlaceV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_2.locals 1 =
              some (.ref .shared (.slice (.int .i64 false))) from rfl,
            show Trusted.MirSemantics.getElem? l17 1 = some s1 from rfl]
        dsimp only [s1]
        rw [ite_eq_right Bool.false_ne_true,
            show (![ProjectionElem.index 7].isEmpty) = true from rfl, ite_eq_left rfl]
        unfold resolveIndexProjsV2 readIndexLocalV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_2.locals 7 = some (.int .isize false) from rfl,
            show Trusted.MirSemantics.getElem? l17 7 = some s2 from rfl]
        dsimp only [s2]
        rw [hIdxW, hIdxS, show (IntWidth.isize.beq .isize && !false) = true from rfl, if_bool_true]
        dsimp only [consResolvedProjV2, resolveIndexProjsV2]
        unfold readDerefProjectedV2 readDerefSliceV2 sliceElemAddrV2 constantIndexOffset
        dsimp only
        rw [show isUnsizedTy (.slice (.int .i64 false)) = true from rfl, if_bool_true,
            show layoutOfTyV2 (.int .i64 false) = some ⟨8, 3⟩ from rfl]
        dsimp only
        have hIdxLe : Nat.ble (idxSv.bits.toNat + 1) len.toNat = true := Nat.ble_eq_true_of_le hIdxLt
        rw [hIdxLe, show (!true) = false from rfl, if_bool_false,
            if_bool_false, hCmp, show (!true) = false from rfl, if_bool_false]
        dsimp only [projectMemoryLayoutV2]
        rw [hAid]; dsimp only
        rw [show findAllocation aid m0.allocations = some a from hFind]; dsimp only
        rw [hLive, hElemBnd, hElemAln, show (!true || !true || !true) = false from rfl, if_bool_false]; dsimp only
        rw [Nat.add_zero, hLoad]
      have hStep18 : evalStepV2 p2 (stateV2 (frameV2 2 3 0 l17) cm m0) =
          .step (stateV2 (frameV2 2 3 1 l18) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l17) hChkOut rfl rfl)
        unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadIdx]; rfl
      have hStep19 : evalStepV2 p2 (stateV2 (frameV2 2 3 1 l18) cm m0) =
          .step (stateV2 (frameV2 2 3 2 l19) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep20 : evalStepV2 p2 (stateV2 (frameV2 2 3 2 l19) cm m0) =
          .step (stateV2 (frameV2 2 5 0 l19) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep21 : evalStepV2 p2 (stateV2 (frameV2 2 5 0 l19) cm m0) =
          .step (stateV2 (frameV2 2 5 1 l20) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep22 : evalStepV2 p2 (stateV2 (frameV2 2 5 1 l20) cm m0) =
          .done (.returned ⟨.scalar outSv, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.scalar outSv, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_step hStep16 (runsV2_step hStep17 (runsV2_step hStep18
                    (runsV2_step hStep19 (runsV2_step hStep20 (runsV2_step hStep21
                      (runsV2_done hStep22 rfl))))))))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; rw [hAid]
      exact ⟨.scalar outSv, hLoad, hRes.2⟩

-- ============================================================================
-- Body 3: `fp8_read_byte_checked(bytes: &[u8], idx: usize) -> u8`
-- ============================================================================

private theorem body3_correct (q : Query)
    (hValid : ValidEntryArgsV2 Captured.body_3 q) :
    WellFormedV2 (entryProgForBody Captured.program 3) q ∧
    match q.args with
    | [.slicePtr pv len, .scalar idxSv] =>
      if Nat.blt idxSv.bits.toNat len.toNat then
        match pv.allocId with
        | none => False
        | some aid =>
          ∃ v : Val,
            loadIndirectV2 (entryMemoryWithCaller q.callerMem) (.int .i8 false)
              ⟨aid, pv.offsetBytes.toNat + idxSv.bits.toNat⟩ = .ok (some v) ∧
            BehaviorV2 (entryProgForBody Captured.program 3) q
              (TerminalOut.returned ⟨v, q.callerMem⟩)
      else
        BehaviorV2 (entryProgForBody Captured.program 3) q
          (TerminalOut.returned ⟨.scalar ⟨.i8, false, BitVec.ofNat 128 0⟩, q.callerMem⟩)
    | _ => False := by
  have hCallerValid := hValid.1
  have hArgsMatch := hValid.2.1
  have hRefs := hValid.2.2.1
  have hDisj := hValid.2.2.2.1
  cases q with
  | mk args cm =>
    let ⟨v0, v1, hArgsEq, hChk0, hChk1⟩ := checkArgsMatchV2_pair_inv hArgsMatch
    let ⟨pv, len, hV0, hPvW⟩ := checkValV2_ref_slice_inv hChk0
    let ⟨idxSv, hV1, hIdxW, hIdxS, hIdxT⟩ := checkValV2_int_inv hChk1
    subst hArgsEq hV0 hV1
    have hRefOk : refValidInMem (entryMemoryWithCaller cm) .shared
        (.slice (.int .i8 false)) (.slicePtr pv len) = .ok () := by
      change refsValidInMemList (entryMemoryWithCaller cm)
        [.ref .shared (.slice (.int .i8 false)), .int .isize false]
        [.slicePtr pv len, .scalar idxSv] = true at hRefs
      dsimp only [refsValidInMemList, refsValidInMem] at hRefs
      cases hR : refValidInMem (entryMemoryWithCaller cm) .shared
          (.slice (.int .i8 false)) (.slicePtr pv len) with
      | error k => rw [hR] at hRefs; cases hRefs
      | ok u => cases u; rfl
    have hEntryEq := entryMemoryForArgsV2_slice_eq cm Captured.body_3 .i8 pv len idxSv hRefOk
    let p3 := entryProgForBody Captured.program 3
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
    let l0 : List LocalSlot := [.immediate none, s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
    let l1 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
    let l2 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
    let l3 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .dead, .dead, .dead, .immediate none, .immediate none]
    let l4 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, .dead, .dead, .immediate none, .immediate none]
    let l5 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, .immediate none, .dead, .immediate none, .immediate none]
    let l6 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate none, s1, .dead, .immediate none, .immediate none]
    let l7 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate (some (.scalar lenSv)), .immediate none, .dead, .immediate none, .immediate none]
    let l8 : List LocalSlot := [.immediate none, s1, s2, .immediate none, s2, .immediate (some (.scalar lenSv)), .dead, .dead, .immediate none, .immediate none]
    let l9 : List LocalSlot := [.immediate none, s1, s2, .immediate (some (.bool cmpB)), .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
    have hStep0 : initStateV2 p3 ⟨[.slicePtr pv len, .scalar idxSv], cm⟩ =
        .ok (stateV2 (frameV2 3 0 0 l0) cm m0) := by
      dsimp only [m0]; rw [← hEntryEq]
      exact initStateV2_ok_of (p := p3) (q := ⟨[.slicePtr pv len, .scalar idxSv], cm⟩)
        (body := Captured.body_3)
        rfl rfl hCallerValid rfl rfl rfl rfl rfl rfl rfl rfl
        hArgsMatch hRefs hDisj
    have hStep1 : evalStepV2 p3 (stateV2 (frameV2 3 0 0 l0) cm m0) =
        .step (stateV2 (frameV2 3 0 1 l1) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep2 : evalStepV2 p3 (stateV2 (frameV2 3 0 1 l1) cm m0) =
        .step (stateV2 (frameV2 3 0 2 l2) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep3 : evalStepV2 p3 (stateV2 (frameV2 3 0 2 l2) cm m0) =
        .step (stateV2 (frameV2 3 0 3 l3) cm m0) :=
      evalStepV2_assign_local rfl rfl rfl rfl rfl
        (writePlaceDestV2_immediate_ok (locals := l2) hChk1 rfl rfl)
    have hStep4 : evalStepV2 p3 (stateV2 (frameV2 3 0 3 l3) cm m0) =
        .step (stateV2 (frameV2 3 0 4 l4) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep5 : evalStepV2 p3 (stateV2 (frameV2 3 0 4 l4) cm m0) =
        .step (stateV2 (frameV2 3 0 5 l5) cm m0) :=
      evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
    have hStep6 : evalStepV2 p3 (stateV2 (frameV2 3 0 5 l5) cm m0) =
        .step (stateV2 (frameV2 3 0 6 l6) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l5) hChk0 rfl rfl)
      exact evalRvalueV2_ref_deref_ok rfl rfl rfl hRefOk
    have hStep7 : evalStepV2 p3 (stateV2 (frameV2 3 0 6 l6) cm m0) =
        .step (stateV2 (frameV2 3 1 0 l7) cm m0) := by
      refine evalStepV2_coreCall_ok (callers := []) (m2 := m0) (resVal := .scalar lenSv)
        rfl rfl rfl rfl rfl rfl rfl rfl ?_ ?_
      · unfold execCoreCallOpWithMemOutcome execAllocCoreCallOutcome execAllocCoreCallInfallible
          execCoreCallWithMemOutcome execCoreCallOp
        dsimp only
        rw [show (!(MirTy.int .isize false).beq (.int .isize false)) = false from rfl,
            if_bool_false, hRefOk]
      · unfold writePlaceV2
        dsimp only [resolvePlaceDestV2]
        exact writePlaceDestV2_immediate_ok (locals := _) hChkLen rfl rfl
    have hStep8 : evalStepV2 p3 (stateV2 (frameV2 3 1 0 l7) cm m0) =
        .step (stateV2 (frameV2 3 1 1 l8) cm m0) :=
      evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
    let l8m : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate (some (.scalar lenSv)), .dead, .dead, .immediate none, .immediate none]
    let l8' : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
    have hStep9 : evalStepV2 p3 (stateV2 (frameV2 3 1 1 l8) cm m0) =
        .step (stateV2 (frameV2 3 1 2 l9) cm m0) := by
      refine evalStepV2_assign_local rfl rfl rfl rfl ?_
        (writePlaceDestV2_immediate_ok (locals := l8') rfl rfl rfl)
      unfold evalRvalueV2; dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_3.locals l8 m0 (.move ⟨4, []⟩) = .ok (.scalar idxSv, l8m, m0) from rfl]
      dsimp only
      rw [show evalPrimitiveOperandV2 Captured.body_3.locals l8m m0 (.move ⟨5, []⟩) = .ok (.scalar lenSv, l8', m0) from rfl]
      dsimp only
      rw [hEvalLt]
    cases hCmp : Nat.blt idxSv.bits.toNat len.toNat with
    | false =>
      have hCmpEq : cmpB = false := hCmp
      let l10 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
      let l11 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
      let l12 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let z8 : ScalarVal := ⟨.i8, false, BitVec.ofNat 128 0⟩
      let l13 : List LocalSlot := [.immediate (some (.scalar z8)), s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let l14 : List LocalSlot := [.immediate (some (.scalar z8)), s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      have hStep10 : evalStepV2 p3 (stateV2 (frameV2 3 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 3 4 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p3 (stateV2 (frameV2 3 4 0 l10) cm m0) =
          .step (stateV2 (frameV2 3 4 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p3 (stateV2 (frameV2 3 4 1 l11) cm m0) =
          .step (stateV2 (frameV2 3 4 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p3 (stateV2 (frameV2 3 4 2 l12) cm m0) =
          .step (stateV2 (frameV2 3 4 3 l13) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l12) rfl rfl rfl)
      have hStep14 : evalStepV2 p3 (stateV2 (frameV2 3 4 3 l13) cm m0) =
          .step (stateV2 (frameV2 3 5 0 l13) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep15 : evalStepV2 p3 (stateV2 (frameV2 3 5 0 l13) cm m0) =
          .step (stateV2 (frameV2 3 5 1 l14) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep16 : evalStepV2 p3 (stateV2 (frameV2 3 5 1 l14) cm m0) =
          .done (.returned ⟨.scalar z8, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.scalar z8, extractReturnMemoryV2 cm m0 _⟩) = _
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
      have hCmpEq : cmpB = true := hCmp
      have hIdxLt : idxSv.bits.toNat < len.toNat := nat_lt_of_blt hCmp
      have hLenPos : 0 < len.toNat := Nat.lt_of_le_of_lt (Nat.zero_le _) hIdxLt
      have hSliceChk : sliceFromRawPartsCheck m0 false 1 0 pv len = .ok (.slicePtr pv len) := by
        let ⟨v, hSC⟩ := refValidInMem_slice_int m0 .i8 pv len hRefOk
        dsimp only [intLayout] at hSC
        have hEq := hSC
        unfold sliceFromRawPartsCheck at hEq
        cases hSR : sliceRefRawCheck m0 false 1 0 pv len with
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
      let ⟨aid, a, hAid, hFind, hLive, hBndAll, hAlnBase, hInitAll⟩ :=
        sliceFromRawPartsCheck_nonempty_inv cm 1 0 pv len (by decide) hLenPos hSliceChk
      have hElemBnd0 : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat * 1) 1 = true :=
        isInBounds_elem a pv.offsetBytes.toNat idxSv.bits.toNat len.toNat 1 hIdxLt hBndAll
      have hElemBnd : isInBounds a (pv.offsetBytes.toNat + idxSv.bits.toNat) 1 = true := by
        rw [Nat.mul_one] at hElemBnd0; exact hElemBnd0
      have hElemAln : isAligned a (pv.offsetBytes.toNat + idxSv.bits.toNat) 0 = true :=
        isAligned_zero a _
      have hSubLe : idxSv.bits.toNat + 1 ≤ len.toNat * 1 := by
        rw [Nat.mul_one]; exact hIdxLt
      have hElemInit : isSliceAllInit ((a.bytes.drop (pv.offsetBytes.toNat + idxSv.bits.toNat)).take 1) = true :=
        isSliceAllInit_subslice pv.offsetBytes.toNat idxSv.bits.toNat 1 (len.toNat * 1) a.bytes hSubLe hInitAll
      let ⟨outSv, hLoad, hChkOut⟩ := loadU8_ok cm aid (pv.offsetBytes.toNat + idxSv.bits.toNat) a
        hFind hLive hElemBnd hElemAln hElemInit
      let l10 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .immediate none, .dead, .dead, .immediate none, .immediate none]
      let l11 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none]
      let l12 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate none, .immediate none]
      let l13 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, .immediate none, .immediate none, .immediate none]
      let l14 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate none, .immediate none]
      let l15 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l16 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate (some (.bool true))]
      let l17 : List LocalSlot := [.immediate none, s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l18 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .immediate none, .dead, .dead, .dead, s2, .immediate (some (.scalar lenSv)), .immediate none]
      let l19 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .immediate none, .dead, .dead, .dead, .dead, .immediate (some (.scalar lenSv)), .immediate none]
      let l20 : List LocalSlot := [.immediate (some (.scalar outSv)), s1, s2, .dead, .dead, .dead, .dead, .dead, .immediate (some (.scalar lenSv)), .immediate none]
      have hStep10 : evalStepV2 p3 (stateV2 (frameV2 3 1 2 l9) cm m0) =
          .step (stateV2 (frameV2 3 2 0 l10) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        unfold evalTerminatorV2; dsimp only [l9, cmpB]; rw [hCmp]; rfl
      have hStep11 : evalStepV2 p3 (stateV2 (frameV2 3 2 0 l10) cm m0) =
          .step (stateV2 (frameV2 3 2 1 l11) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep12 : evalStepV2 p3 (stateV2 (frameV2 3 2 1 l11) cm m0) =
          .step (stateV2 (frameV2 3 2 2 l12) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep13 : evalStepV2 p3 (stateV2 (frameV2 3 2 2 l12) cm m0) =
          .step (stateV2 (frameV2 3 2 3 l13) cm m0) :=
        evalStepV2_storageLive rfl rfl rfl rfl rfl rfl rfl
      have hStep14 : evalStepV2 p3 (stateV2 (frameV2 3 2 3 l13) cm m0) =
          .step (stateV2 (frameV2 3 2 4 l14) cm m0) :=
        evalStepV2_assign_local rfl rfl rfl rfl rfl
          (writePlaceDestV2_immediate_ok (locals := l13) hChk1 rfl rfl)
      have hStep15 : evalStepV2 p3 (stateV2 (frameV2 3 2 4 l14) cm m0) =
          .step (stateV2 (frameV2 3 2 5 l15) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l14) hChkLen rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalOperandToSlotV2 Captured.body_3.locals l14 m0 (.copy ⟨1, []⟩) =
              .ok (.ref .shared (.slice (.int .i8 false)), some (.slicePtr pv len), l14, m0) from rfl]
        dsimp only [lenSv]
        rw [show (!(MirTy.int IntWidth.isize false).beq (MirTy.int IntWidth.isize false)) = false from rfl,
            ite_eq_right Bool.false_ne_true, hRefOk]
      have hStep16 : evalStepV2 p3 (stateV2 (frameV2 3 2 5 l15) cm m0) =
          .step (stateV2 (frameV2 3 2 6 l16) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l15) rfl rfl rfl)
        unfold evalRvalueV2; dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_3.locals l15 m0 (.copy ⟨7, []⟩) = .ok (.scalar idxSv, l15, m0) from rfl]
        dsimp only
        rw [show evalPrimitiveOperandV2 Captured.body_3.locals l15 m0 (.copy ⟨8, []⟩) = .ok (.scalar lenSv, l15, m0) from rfl]
        dsimp only
        rw [hEvalLt, hCmp]
      have hStep17 : evalStepV2 p3 (stateV2 (frameV2 3 2 6 l16) cm m0) =
          .step (stateV2 (frameV2 3 3 0 l17) cm m0) := by
        refine (evalStepV2_term rfl rfl rfl rfl).trans ?_
        rfl
      have hReadIdx : readPlaceV2 Captured.body_3.locals l17 m0 false ⟨1, [.deref, .index 7]⟩ =
          .ok (.int .i8 false, some (.scalar outSv), l17, m0) := by
        unfold readPlaceV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_3.locals 1 =
              some (.ref .shared (.slice (.int .i8 false))) from rfl,
            show Trusted.MirSemantics.getElem? l17 1 = some s1 from rfl]
        dsimp only [s1]
        rw [ite_eq_right Bool.false_ne_true,
            show (![ProjectionElem.index 7].isEmpty) = true from rfl, ite_eq_left rfl]
        unfold resolveIndexProjsV2 readIndexLocalV2
        rw [show Trusted.MirSemantics.getElem? Captured.body_3.locals 7 = some (.int .isize false) from rfl,
            show Trusted.MirSemantics.getElem? l17 7 = some s2 from rfl]
        dsimp only [s2]
        rw [hIdxW, hIdxS, show (IntWidth.isize.beq .isize && !false) = true from rfl, if_bool_true]
        dsimp only [consResolvedProjV2, resolveIndexProjsV2]
        unfold readDerefProjectedV2 readDerefSliceV2 sliceElemAddrV2 constantIndexOffset
        dsimp only
        rw [show isUnsizedTy (.slice (.int .i8 false)) = true from rfl, if_bool_true,
            show layoutOfTyV2 (.int .i8 false) = some ⟨1, 0⟩ from rfl]
        dsimp only
        have hIdxLe : Nat.ble (idxSv.bits.toNat + 1) len.toNat = true := Nat.ble_eq_true_of_le hIdxLt
        rw [hIdxLe, show (!true) = false from rfl, if_bool_false,
            if_bool_false, hCmp, show (!true) = false from rfl, if_bool_false]
        dsimp only [projectMemoryLayoutV2]
        rw [hAid]; dsimp only
        rw [show findAllocation aid m0.allocations = some a from hFind]; dsimp only
        rw [Nat.mul_one, hLive, hElemBnd, hElemAln, show (!true || !true || !true) = false from rfl, if_bool_false]; dsimp only
        rw [Nat.add_zero, hLoad]
      have hStep18 : evalStepV2 p3 (stateV2 (frameV2 3 3 0 l17) cm m0) =
          .step (stateV2 (frameV2 3 3 1 l18) cm m0) := by
        refine evalStepV2_assign_local rfl rfl rfl rfl ?_
          (writePlaceDestV2_immediate_ok (locals := l17) hChkOut rfl rfl)
        unfold evalRvalueV2 evalOperandToSlotV2; dsimp only; rw [hReadIdx]; rfl
      have hStep19 : evalStepV2 p3 (stateV2 (frameV2 3 3 1 l18) cm m0) =
          .step (stateV2 (frameV2 3 3 2 l19) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep20 : evalStepV2 p3 (stateV2 (frameV2 3 3 2 l19) cm m0) =
          .step (stateV2 (frameV2 3 5 0 l19) cm m0) :=
        evalStepV2_goto rfl rfl rfl rfl rfl
      have hStep21 : evalStepV2 p3 (stateV2 (frameV2 3 5 0 l19) cm m0) =
          .step (stateV2 (frameV2 3 5 1 l20) cm m0) :=
        evalStepV2_storageDead rfl rfl rfl rfl rfl rfl rfl
      have hStep22 : evalStepV2 p3 (stateV2 (frameV2 3 5 1 l20) cm m0) =
          .done (.returned ⟨.scalar outSv, cm⟩) := by
        change StepResult.done (TerminalOut.returned
          ⟨.scalar outSv, extractReturnMemoryV2 cm m0 _⟩) = _
        rw [extractReturnMemoryV2_entry_eq _ hCallerValid]
      have hRes := wellFormed_and_behaviorV2_of_runsV2 hStep0
        (runsV2_step hStep1 (runsV2_step hStep2 (runsV2_step hStep3
          (runsV2_step hStep4 (runsV2_step hStep5 (runsV2_step hStep6
            (runsV2_step hStep7 (runsV2_step hStep8 (runsV2_step hStep9
              (runsV2_step hStep10 (runsV2_step hStep11 (runsV2_step hStep12
                (runsV2_step hStep13 (runsV2_step hStep14 (runsV2_step hStep15
                  (runsV2_step hStep16 (runsV2_step hStep17 (runsV2_step hStep18
                    (runsV2_step hStep19 (runsV2_step hStep20 (runsV2_step hStep21
                      (runsV2_done hStep22 rfl))))))))))))))))))))))
      refine ⟨hRes.1, ?_⟩
      dsimp only; rw [hCmp]; rw [hAid]
      exact ⟨.scalar outSv, hLoad, hRes.2⟩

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
          refine ⟨hFound, rfl, fun q hValid _ => (body2_correct q hValid).1⟩
        | succ d3 =>
          cases d3 with
          | zero =>
            have hEq : Captured.body_3 = body := Option.some.inj hFound
            subst hEq
            refine ⟨hFound, rfl, fun q hValid _ => (body3_correct q hValid).1⟩
          | succ _ => cases hFound
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro q hValid
      exact (body0_correct q hValid).2
    · intro q hValid
      exact (body1_correct q hValid).2
    · intro q hValid
      exact (body2_correct q hValid).2
    · intro q hValid
      exact (body3_correct q hValid).2

end Proof
