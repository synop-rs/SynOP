module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def boolOut (b : Bool) : TerminalOut :=
  .returned ⟨.bool b, ⟨[]⟩⟩

def u32Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i32, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u8Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i8, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u64Arg (n : Nat) : Val :=
  .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

def u32Arg (n : Nat) : Val :=
  .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def u8Arg (n : Nat) : Val :=
  .scalar ⟨.i8, false, BitVec.ofNat 128 n⟩

noncomputable def evalsTo (program : Program) (defId : DefId) (args : List Val) (out : TerminalOut) : Prop :=
  let entry := entryProgForBody program defId
  let call : Query := { args := args }
  SatisfiesPost entry call (fun outcome => outcome = out) ∧
    (¬ Diverges entry call) ∧ Behavior entry call out

/-- Functional boundary invariants across all 9 `synop-dtype` scalar primitives:
- `body_0..4`: all 5 FP8 / UE8M0 8-lane SWAR NaN detectors (E4M3FN, E5M2, FNUZ 0x80, UE8M0 0xFF)
- `body_5..6`: Philox4x32 SC11 multiplier `0xD2511F53 * 0xFFFFFFFF` exact hi/lo split
- `body_7..8`: NVFP4/MXFP4 2x4-bit nibble pack & hi-nibble unpack roundtrip
-/
noncomputable def dtypeInvariants (program : Program) : Prop :=
  -- body_0: fp8_swar_has_byte_eq
  evalsTo program 0 [u64Arg 0x7F7F7F7F7F7F7F7F, u8Arg 0x80] (boolOut false) ∧
  evalsTo program 0 [u64Arg 0x7F7F807F7F7F7F7F, u8Arg 0x80] (boolOut true) ∧
  -- body_1: fp8_e4m3fn_swar_has_nan
  evalsTo program 1 [u64Arg 0x7E7E7E7E7E7E7E7E] (boolOut false) ∧
  evalsTo program 1 [u64Arg 0x7E7E7E7F7E7E7E7E] (boolOut true) ∧
  -- body_2: fp8_e5m2_swar_has_nan
  evalsTo program 2 [u64Arg 0x7C7C7C7C7C7C7C7C] (boolOut false) ∧
  evalsTo program 2 [u64Arg 0x7C7C7D7C7C7C7C7C] (boolOut true) ∧
  -- body_3: fp8_e4m3fnuz_swar_has_nan (0x80 = NaN, 0x00 = +0)
  evalsTo program 3 [u64Arg 0x0000000000000000] (boolOut false) ∧
  evalsTo program 3 [u64Arg 0x0000008000000000] (boolOut true) ∧
  -- body_4: fp8_ue8m0_swar_has_nan (0xFE = max finite, 0xFF = NaN)
  evalsTo program 4 [u64Arg 0xFEFEFEFEFEFEFEFE] (boolOut false) ∧
  evalsTo program 4 [u64Arg 0xFEFEFEFEFEFEFEFF] (boolOut true) ∧
  -- body_5 & body_6: Philox4x32 multiplier 0xD2511F53 * 0xFFFFFFFF
  -- (0xD2511F53 * (2^32 - 1) = (0xD2511F52 << 32) | 0x2DAEE0AD)
  evalsTo program 5 [u32Arg 0xD2511F53, u32Arg 0xFFFFFFFF] (u32Out 0xD2511F52) ∧
  evalsTo program 6 [u32Arg 0xD2511F53, u32Arg 0xFFFFFFFF] (u32Out 0x2DAEE0AD) ∧
  -- body_7 & body_8: NVFP4/MXFP4 pack/unpack (lo=0x0A, hi=0x0D -> 0xDA -> hi=0x0D)
  evalsTo program 7 [u8Arg 0xFA, u8Arg 0xED] (u8Out 0xDA) ∧
  evalsTo program 8 [u8Arg 0xDA] (u8Out 0x0D)

noncomputable def specs : Specs := ⟨fun _ _ => True, dtypeInvariants⟩

end Spec

end
