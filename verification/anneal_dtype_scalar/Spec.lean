module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def boolOut (b : Bool) : TerminalOut :=
  .returned ⟨.bool b, ⟨[]⟩⟩

def u64Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i64, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u32Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i32, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u16Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i16, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u8Out (n : Nat) : TerminalOut :=
  .returned ⟨.scalar ⟨.i8, false, BitVec.ofNat 128 n⟩, ⟨[]⟩⟩

def u64Arg (n : Nat) : Val :=
  .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

def u32Arg (n : Nat) : Val :=
  .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def u16Arg (n : Nat) : Val :=
  .scalar ⟨.i16, false, BitVec.ofNat 128 n⟩

def u8Arg (n : Nat) : Val :=
  .scalar ⟨.i8, false, BitVec.ofNat 128 n⟩

noncomputable def evalsTo (program : Program) (defId : DefId) (args : List Val) (out : TerminalOut) : Prop :=
  let entry := entryProgForBody program defId
  let call : Query := { args := args }
  SatisfiesPost entry call (fun outcome => outcome = out) ∧
    (¬ Diverges entry call) ∧ Behavior entry call out

/-- Functional boundary invariants across all 15 `synop-dtype` scalar primitives:
- `body_0..4`: all 5 FP8 / UE8M0 8-lane SWAR NaN detectors
- `body_5..6`: Philox4x32 SC11 multiplier `0xD2511F53 * 0xFFFFFFFF` exact hi/lo split
- `body_7..9`: NVFP4/MXFP4 2x4-bit nibble pack & hi/lo unpack roundtrip
- `body_10..11`: BF16 <-> F32 widening & branchless RNE tie-to-even rounding (`1.0f32 = 0x3F800000`,
  tie-to-even `0x3F808000 -> 0x3F80` vs odd tie `0x3F818000 -> 0x3F82`)
- `body_12`: BitPacked1 tail-masking
- `body_13..14`: FP8 abs & sign negation
-/
noncomputable def dtypeInvariants (program : Program) : Prop :=
  evalsTo program 0 [u64Arg 0x7F7F7F7F7F7F7F7F, u8Arg 0x80] (boolOut false) ∧
  evalsTo program 0 [u64Arg 0x7F7F807F7F7F7F7F, u8Arg 0x80] (boolOut true) ∧
  evalsTo program 1 [u64Arg 0x7E7E7E7E7E7E7E7E] (boolOut false) ∧
  evalsTo program 1 [u64Arg 0x7E7E7E7F7E7E7E7E] (boolOut true) ∧
  evalsTo program 2 [u64Arg 0x7C7C7C7C7C7C7C7C] (boolOut false) ∧
  evalsTo program 2 [u64Arg 0x7C7C7D7C7C7C7C7C] (boolOut true) ∧
  evalsTo program 3 [u64Arg 0x0000000000000000] (boolOut false) ∧
  evalsTo program 3 [u64Arg 0x0000008000000000] (boolOut true) ∧
  evalsTo program 4 [u64Arg 0xFEFEFEFEFEFEFEFE] (boolOut false) ∧
  evalsTo program 4 [u64Arg 0xFEFEFEFEFEFEFEFF] (boolOut true) ∧
  evalsTo program 5 [u32Arg 0xD2511F53, u32Arg 0xFFFFFFFF] (u32Out 0xD2511F52) ∧
  evalsTo program 6 [u32Arg 0xD2511F53, u32Arg 0xFFFFFFFF] (u32Out 0x2DAEE0AD) ∧
  evalsTo program 7 [u8Arg 0xFA, u8Arg 0xED] (u8Out 0xDA) ∧
  evalsTo program 8 [u8Arg 0xDA] (u8Out 0x0D) ∧
  evalsTo program 9 [u8Arg 0xDA] (u8Out 0x0A) ∧
  -- BF16 <-> F32 widening & IEEE-754 RNE tie-to-even verification
  evalsTo program 10 [u16Arg 0x3F80] (u32Out 0x3F800000) ∧
  evalsTo program 11 [u32Arg 0x3F808000] (u16Out 0x3F80) ∧
  evalsTo program 11 [u32Arg 0x3F818000] (u16Out 0x3F82) ∧
  -- BitPacked1 tail-mask & FP8 abs/neg
  evalsTo program 12 [u64Arg 0xFFFFFFFFFFFFFFFF, u64Arg 0x00000000000000FF] (u64Out 0xFF) ∧
  evalsTo program 13 [u8Arg 0xBE] (u8Out 0x3E) ∧
  evalsTo program 14 [u8Arg 0x3E] (u8Out 0xBE)

noncomputable def specs : Specs := ⟨fun _ _ => True, dtypeInvariants⟩

end Spec

end
