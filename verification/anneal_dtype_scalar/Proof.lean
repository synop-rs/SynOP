module
prelude
public import Expected
import Anneal.MirWp
import Anneal.MirSymExec

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirSymExec Anneal.MirTotal

private theorem evalsTo_of_exec {defId : DefId} {args : List Val} {out : TerminalOut} {fuel : Nat}
    (h : execProg (entryProgForBody Captured.program defId) fuel { args := args }
      (fun outcome => outcome = out)) :
    Spec.evalsTo Captured.program defId args out := by
  have ⟨post, terminates, _, returned, result⟩ :=
    wellFormed_and_spec_of_wp (entryProgForBody Captured.program defId)
      { args := args } fuel (fun outcome => outcome = out)
      (wpProg_of_execProg h)
  exact ⟨post, terminates, result ▸ returned⟩

private theorem intWidth_eq_of_beq {a b : IntWidth} (h : a.beq b = true) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem bool_and_true_left {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a with
  | false => cases h
  | true => exact ⟨rfl, h⟩

private theorem symVar_eval_eq_of_checkVal {v : Val} {w : IntWidth} {id : Nat} {env : SymEnv}
    (hEnv : env id = v)
    (hChk : checkVal v (.int w false) = true) :
    (SymVal.scalar (.var id w false)).eval env = v := by
  unfold checkVal at hChk
  cases hTy : v.ty? with
  | none =>
    rw [hTy] at hChk
    cases hChk
  | some vTy =>
    rw [hTy] at hChk
    dsimp only at hChk
    cases v with
    | scalar sv =>
      cases sv with
      | mk sw ss sb =>
        unfold Val.ty? at hTy
        dsimp only at hTy
        cases hWf : ScalarVal.wf { width := sw, signed := ss, bits := sb } with
        | false =>
          rw [hWf] at hTy
          cases hTy
        | true =>
          rw [hWf] at hTy
          have hTyEq : MirTy.int sw ss = vTy := Option.some.inj hTy
          subst hTyEq
          dsimp only [MirTy.beq] at hChk
          let ⟨hW, hS⟩ := bool_and_true_left hChk
          have hwEq : sw = w := intWidth_eq_of_beq hW
          subst hwEq
          cases ss with
          | true => cases hS
          | false =>
            have hEqBits : truncateBits sw sb = sb := by
              unfold ScalarVal.wf at hWf
              exact eq_of_beq hWf
            dsimp only [SymVal.eval, SymScalar.eval]
            rw [hEnv]
            dsimp only
            rw [truncateBitsComp_eq, hEqBits]
    | bool _ =>
      unfold Val.ty? at hTy; cases Option.some.inj hTy; cases hChk
    | char _ =>
      unfold Val.ty? at hTy; cases Option.some.inj hTy; cases hChk
    | ordering _ =>
      unfold Val.ty? at hTy; cases Option.some.inj hTy; cases hChk
    | unit =>
      unfold Val.ty? at hTy; cases Option.some.inj hTy; cases hChk
    | enumVal ety variant =>
      unfold Val.ty? at hTy
      dsimp only at hTy
      cases hE : (enumAdmitted ety && variant.blt ety.discriminants.length) with
      | false => rw [hE] at hTy; cases hTy
      | true => rw [hE] at hTy; cases Option.some.inj hTy; cases hChk
    | tuple fields =>
      unfold Val.ty? at hTy
      cases fields with
      | nil => cases hTy
      | cons f0 fs1 =>
        cases f0 with
        | scalar sv =>
          cases fs1 with
          | nil => cases hTy
          | cons f1 fs2 =>
            cases f1 with
            | bool b =>
              cases fs2 with
              | cons _ _ => cases hTy
              | nil =>
                dsimp only at hTy
                cases hWf : sv.wf with
                | false => rw [hWf] at hTy; cases hTy
                | true => rw [hWf] at hTy; cases Option.some.inj hTy; cases hChk
            | _ => cases hTy
        | _ => cases hTy
    | ptr _ => unfold Val.ty? at hTy; cases hTy
    | slicePtr _ _ => unfold Val.ty? at hTy; cases hTy
    | vec _ _ _ => unfold Val.ty? at hTy; cases hTy
    | boxPtr _ => unfold Val.ty? at hTy; cases hTy
    | rangeTo _ => unfold Val.ty? at hTy; cases hTy
    | rangeFrom _ => unfold Val.ty? at hTy; cases hTy
    | range _ _ => unfold Val.ty? at hTy; cases hTy
    | optionVal _ => unfold Val.ty? at hTy; cases hTy
    | array _ => unfold Val.ty? at hTy; cases hTy
    | adtVal _ _ => unfold Val.ty? at hTy; cases hTy
    | bytes _ => unfold Val.ty? at hTy; cases hTy
    | dynPtr _ _ => unfold Val.ty? at hTy; cases hTy
    | dynMeta _ => unfold Val.ty? at hTy; cases hTy

private theorem cover_1_scalar {body : Body} {w : IntWidth}
    (hParams : (body.locals.drop 1).take body.argumentCount = [.int w false]) :
    ∀ args : List Val, ValidEntryArgs body args →
      (body.isUnsafe = true → True) →
      ∃ env : SymEnv, [SymVal.scalar (.var 0 w false)].map (SymVal.eval env) = args := by
  intro args valid _
  unfold ValidEntryArgs at valid
  rw [hParams] at valid
  cases args with
  | nil => cases valid
  | cons a0 rest =>
    dsimp only [checkArgsMatch] at valid
    let ⟨h0, hRest⟩ := bool_and_true_left valid
    cases rest with
    | cons _ _ => cases hRest
    | nil =>
      refine ⟨fun i => if i = 0 then a0 else .unit, ?_⟩
      dsimp only [List.map]
      rw [symVar_eval_eq_of_checkVal (id := 0) (by rfl) h0]

private theorem cover_2_scalar {body : Body} {w0 w1 : IntWidth}
    (hParams : (body.locals.drop 1).take body.argumentCount = [.int w0 false, .int w1 false]) :
    ∀ args : List Val, ValidEntryArgs body args →
      (body.isUnsafe = true → True) →
      ∃ env : SymEnv,
        [SymVal.scalar (.var 0 w0 false), SymVal.scalar (.var 1 w1 false)].map
          (SymVal.eval env) = args := by
  intro args valid _
  unfold ValidEntryArgs at valid
  rw [hParams] at valid
  cases args with
  | nil => cases valid
  | cons a0 rest =>
    dsimp only [checkArgsMatch] at valid
    let ⟨h0, hRest1⟩ := bool_and_true_left valid
    cases rest with
    | nil => cases hRest1
    | cons a1 rest2 =>
      dsimp only [checkArgsMatch] at hRest1
      let ⟨h1, hRest2⟩ := bool_and_true_left hRest1
      cases rest2 with
      | cons _ _ => cases hRest2
      | nil =>
        refine ⟨fun i => if i = 0 then a0 else if i = 1 then a1 else .unit, ?_⟩
        dsimp only [List.map]
        rw [symVar_eval_eq_of_checkVal (id := 0) (by rfl) h0]
        rw [symVar_eval_eq_of_checkVal (id := 1) (by rfl) h1]

-- Universal UB-freedom proofs for all 15 functions via linear-time `symRunSteps`:

private theorem verified_body_0 :
    BodyVerified Captured.program 0 Captured.body_0 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_0 48
      (symEntry Captured.body_0 [SymVal.scalar (.var 0 .i64 false), SymVal.scalar (.var 1 .i8 false)]) =
      .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 0) (body := Captured.body_0)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_2_scalar rfl)

private theorem verified_body_1 :
    BodyVerified Captured.program 1 Captured.body_1 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_1 48
      (symEntry Captured.body_1 [SymVal.scalar (.var 0 .i64 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 1) (body := Captured.body_1)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_2 :
    BodyVerified Captured.program 2 Captured.body_2 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_2 48
      (symEntry Captured.body_2 [SymVal.scalar (.var 0 .i64 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 2) (body := Captured.body_2)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_3 :
    BodyVerified Captured.program 3 Captured.body_3 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_3 48
      (symEntry Captured.body_3 [SymVal.scalar (.var 0 .i64 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 3) (body := Captured.body_3)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_4 :
    BodyVerified Captured.program 4 Captured.body_4 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_4 48
      (symEntry Captured.body_4 [SymVal.scalar (.var 0 .i64 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 4) (body := Captured.body_4)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_5 :
    BodyVerified Captured.program 5 Captured.body_5 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_5 48
      (symEntry Captured.body_5 [SymVal.scalar (.var 0 .i32 false), SymVal.scalar (.var 1 .i32 false)]) =
      .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 5) (body := Captured.body_5)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_2_scalar rfl)

private theorem verified_body_6 :
    BodyVerified Captured.program 6 Captured.body_6 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_6 48
      (symEntry Captured.body_6 [SymVal.scalar (.var 0 .i32 false), SymVal.scalar (.var 1 .i32 false)]) =
      .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 6) (body := Captured.body_6)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_2_scalar rfl)

private theorem verified_body_7 :
    BodyVerified Captured.program 7 Captured.body_7 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_7 48
      (symEntry Captured.body_7 [SymVal.scalar (.var 0 .i8 false), SymVal.scalar (.var 1 .i8 false)]) =
      .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 7) (body := Captured.body_7)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_2_scalar rfl)

private theorem verified_body_8 :
    BodyVerified Captured.program 8 Captured.body_8 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_8 48
      (symEntry Captured.body_8 [SymVal.scalar (.var 0 .i8 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 8) (body := Captured.body_8)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_9 :
    BodyVerified Captured.program 9 Captured.body_9 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_9 48
      (symEntry Captured.body_9 [SymVal.scalar (.var 0 .i8 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 9) (body := Captured.body_9)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_10 :
    BodyVerified Captured.program 10 Captured.body_10 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_10 48
      (symEntry Captured.body_10 [SymVal.scalar (.var 0 .i16 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 10) (body := Captured.body_10)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_11 :
    BodyVerified Captured.program 11 Captured.body_11 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_11 48
      (symEntry Captured.body_11 [SymVal.scalar (.var 0 .i32 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 11) (body := Captured.body_11)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_12 :
    BodyVerified Captured.program 12 Captured.body_12 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_12 48
      (symEntry Captured.body_12 [SymVal.scalar (.var 0 .i64 false), SymVal.scalar (.var 1 .i64 false)]) =
      .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 12) (body := Captured.body_12)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_2_scalar rfl)

private theorem verified_body_13 :
    BodyVerified Captured.program 13 Captured.body_13 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_13 48
      (symEntry Captured.body_13 [SymVal.scalar (.var 0 .i8 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 13) (body := Captured.body_13)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem verified_body_14 :
    BodyVerified Captured.program 14 Captured.body_14 (fun _ => True) := by
  have hSteps : ∃ out, symRunSteps Captured.body_14 48
      (symEntry Captured.body_14 [SymVal.scalar (.var 0 .i8 false)]) = .ret out := ⟨_, rfl⟩
  let ⟨_, hS⟩ := hSteps
  exact symRun_bodyVerified (p := Captured.program) (defId := 14) (body := Captured.body_14)
    rfl rfl (symRunSteps_ret_symRun hS) (cover_1_scalar rfl)

private theorem functional_invariants : Spec.dtypeInvariants Captured.program := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl
  · exact evalsTo_of_exec (fuel := 64) rfl

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, functional_invariants⟩
  intro id body found
  cases id with
  | zero => have h : Captured.body_0 = body := Option.some.inj found; subst body; exact verified_body_0
  | succ id => cases id with
    | zero => have h : Captured.body_1 = body := Option.some.inj found; subst body; exact verified_body_1
    | succ id => cases id with
      | zero => have h : Captured.body_2 = body := Option.some.inj found; subst body; exact verified_body_2
      | succ id => cases id with
        | zero => have h : Captured.body_3 = body := Option.some.inj found; subst body; exact verified_body_3
        | succ id => cases id with
          | zero => have h : Captured.body_4 = body := Option.some.inj found; subst body; exact verified_body_4
          | succ id => cases id with
            | zero => have h : Captured.body_5 = body := Option.some.inj found; subst body; exact verified_body_5
            | succ id => cases id with
              | zero => have h : Captured.body_6 = body := Option.some.inj found; subst body; exact verified_body_6
              | succ id => cases id with
                | zero => have h : Captured.body_7 = body := Option.some.inj found; subst body; exact verified_body_7
                | succ id => cases id with
                  | zero => have h : Captured.body_8 = body := Option.some.inj found; subst body; exact verified_body_8
                  | succ id => cases id with
                    | zero => have h : Captured.body_9 = body := Option.some.inj found; subst body; exact verified_body_9
                    | succ id => cases id with
                      | zero => have h : Captured.body_10 = body := Option.some.inj found; subst body; exact verified_body_10
                      | succ id => cases id with
                        | zero => have h : Captured.body_11 = body := Option.some.inj found; subst body; exact verified_body_11
                        | succ id => cases id with
                          | zero => have h : Captured.body_12 = body := Option.some.inj found; subst body; exact verified_body_12
                          | succ id => cases id with
                            | zero => have h : Captured.body_13 = body := Option.some.inj found; subst body; exact verified_body_13
                            | succ id => cases id with
                              | zero => have h : Captured.body_14 = body := Option.some.inj found; subst body; exact verified_body_14
                              | succ id => cases found

end Proof
