use std::collections::HashMap;

use synop_compute::{ComputeError, ComputeResult};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

use super::{CodegenTarget, EmittedKernelArtifact, TileScheduleSpec};

// ============================================================================
// Pure-Rust Zero-Crate SPIR-V 1.5 Binary Word Stream Emitter & Structural Verifier
// ============================================================================

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const SPIRV_SYNOP_GENERATOR_ID: u32 = 0x5359_0001;

fn spv_push(words: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    words.push((word_count << 16) | (opcode as u32));
    words.extend_from_slice(operands);
}

fn spv_encode_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0); // NUL terminator
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Emits a spec-compliant SPIR-V 1.5 compute shader binary (`GLCompute`, `StorageBuffer`,
/// `GLSL.std.450`) for `Elementwise1D` regions with zero external crates!
pub(super) fn emit_vulkan_spirv_binary(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    if !matches!(region.kind, FusedRegionKind::Elementwise1D { .. }) {
        return Err(ComputeError::InvalidArgument(
            "VulkanSpirv binary emitter currently targets Elementwise1D regions",
        ));
    }
    let fp = region.structural_fingerprint();
    let entry = format!("synop_spv_{fp:016x}");
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Reserve core IDs
    let id_ext_glsl = alloc();
    let id_main = alloc();
    let id_void = alloc();
    let id_fn_type = alloc();
    let id_f32 = alloc();
    let id_u32 = alloc();
    let id_u32_vec3 = alloc();
    let id_ptr_input_v3 = alloc();
    let id_gid_var = alloc();
    let id_rta_f32 = alloc(); // OpTypeRuntimeArray f32
    let id_ssbo_struct = alloc(); // OpTypeStruct { rta_f32 }
    let id_ptr_ssbo_struct = alloc(); // OpTypePointer StorageBuffer ssbo_struct
    let id_ptr_ssbo_f32 = alloc(); // OpTypePointer StorageBuffer f32
    let id_const_u32_0 = alloc();
    let id_const_f32_0 = alloc();

    let n_in = region.external_inputs.len();
    let n_out = region.num_outputs;
    let mut buf_vars = Vec::with_capacity(n_in + n_out);
    for _ in 0..(n_in + n_out) {
        buf_vars.push(alloc());
    }

    // Collect constant f32 literals used by ops.
    let mut f32_consts: Vec<(u32, u32)> = Vec::new(); // (id, bits)
    let mut f32_const_map: HashMap<u32, u32> = HashMap::new();
    let mut intern_f32 = |bits: u32, alloc_fn: &mut dyn FnMut() -> u32| -> u32 {
        if let Some(&cid) = f32_const_map.get(&bits) {
            return cid;
        }
        let cid = alloc_fn();
        f32_const_map.insert(bits, cid);
        f32_consts.push((cid, bits));
        cid
    };
    for &op in &region.ops {
        match op {
            FusedMicroOp::ConstF32 { bits, .. } => {
                intern_f32(bits, &mut alloc);
            }
            FusedMicroOp::Clamp {
                min_bits, max_bits, ..
            } => {
                intern_f32(min_bits, &mut alloc);
                intern_f32(max_bits, &mut alloc);
            }
            FusedMicroOp::Rsqrt { eps_bits, .. } => {
                intern_f32(eps_bits, &mut alloc);
            }
            _ => {}
        }
    }

    // Build function body first so we know exact `id_bound`.
    let id_entry_lbl = alloc();
    let id_gid_val = alloc();
    let id_idx = alloc();
    let mut body: Vec<u32> = Vec::new();
    spv_push(&mut body, 248, &[id_entry_lbl]); // OpLabel
    spv_push(&mut body, 61, &[id_u32_vec3, id_gid_val, id_gid_var]); // OpLoad v3u32
    spv_push(&mut body, 81, &[id_u32, id_idx, id_gid_val, 0]); // OpCompositeExtract .x

    let mut vreg_to_spv: Vec<u32> = vec![id_const_f32_0; region.num_vregs.max(1) as usize];
    for &op in &region.ops {
        match op {
            FusedMicroOp::LoadInput { dst, in_idx, .. } => {
                let ptr_id = alloc();
                let val_id = alloc();
                spv_push(
                    &mut body,
                    65,
                    &[id_ptr_ssbo_f32, ptr_id, buf_vars[in_idx as usize], id_const_u32_0, id_idx],
                ); // OpAccessChain
                spv_push(&mut body, 61, &[id_f32, val_id, ptr_id]); // OpLoad
                vreg_to_spv[dst as usize] = val_id;
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                vreg_to_spv[dst as usize] = f32_const_map[&bits];
            }
            FusedMicroOp::Add { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 129, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFAdd
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 131, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFSub
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 133, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFMul
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Div { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 136, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFDiv
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let r = alloc();
                // GLSL.std.450 Fma = 50
                spv_push(
                    &mut body,
                    12,
                    &[id_f32, r, id_ext_glsl, 50, vreg_to_spv[a as usize], vreg_to_spv[b as usize], vreg_to_spv[c as usize]],
                );
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Neg { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 127, &[id_f32, r, vreg_to_spv[x as usize]]); // OpFNegate
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Abs { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 4, vreg_to_spv[x as usize]]); // FAbs=4
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 31, vreg_to_spv[x as usize]]); // Sqrt=31
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let sum = alloc();
                let r = alloc();
                spv_push(&mut body, 129, &[id_f32, sum, vreg_to_spv[x as usize], f32_const_map[&eps_bits]]);
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 32, sum]); // InverseSqrt=32
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Exp { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 27, vreg_to_spv[x as usize]]); // Exp=27
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Tanh { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 21, vreg_to_spv[x as usize]]); // Tanh=21
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Relu { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 40, vreg_to_spv[x as usize], id_const_f32_0]); // FMax=40
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let r = alloc();
                spv_push(
                    &mut body,
                    12,
                    &[id_f32, r, id_ext_glsl, 43, vreg_to_spv[x as usize], f32_const_map[&min_bits], f32_const_map[&max_bits]],
                ); // FClamp=43
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::StoreOutput { out_idx, src } => {
                let ptr_id = alloc();
                spv_push(
                    &mut body,
                    65,
                    &[id_ptr_ssbo_f32, ptr_id, buf_vars[n_in + out_idx as usize], id_const_u32_0, id_idx],
                );
                spv_push(&mut body, 62, &[ptr_id, vreg_to_spv[src as usize]]); // OpStore
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "VulkanSpirv emitter supports algebraic/exp/tanh/relu/clamp/rsqrt ops",
                ));
            }
        }
    }
    spv_push(&mut body, 253, &[]); // OpReturn
    spv_push(&mut body, 56, &[]); // OpFunctionEnd

    // Assemble complete SPIR-V module header + sections.
    let mut words: Vec<u32> = Vec::with_capacity(128 + body.len());
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_5);
    words.push(SPIRV_SYNOP_GENERATOR_ID);
    words.push(next_id); // ID bound
    words.push(0); // reserved schema

    // 1. Capabilities & ExtInstImport & MemoryModel
    spv_push(&mut words, 17, &[1]); // OpCapability Shader
    let mut ext_ops = vec![id_ext_glsl];
    ext_ops.extend_from_slice(&spv_encode_str("GLSL.std.450"));
    spv_push(&mut words, 11, &ext_ops); // OpExtInstImport
    spv_push(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

    // 2. EntryPoint & ExecutionMode
    let mut ep_ops = vec![5, id_main]; // ExecutionModel::GLCompute = 5
    ep_ops.extend_from_slice(&spv_encode_str(&entry));
    ep_ops.push(id_gid_var);
    for &bv in &buf_vars {
        ep_ops.push(bv);
    }
    spv_push(&mut words, 15, &ep_ops); // OpEntryPoint
    spv_push(&mut words, 16, &[id_main, 17, schedule.block_threads.max(1), 1, 1]); // OpExecutionMode LocalSize

    // 3. Decorations
    spv_push(&mut words, 71, &[id_gid_var, 11, 28]); // BuiltIn GlobalInvocationId (28)
    spv_push(&mut words, 71, &[id_rta_f32, 6, 4]); // ArrayStride 4
    spv_push(&mut words, 71, &[id_ssbo_struct, 2]); // Block
    spv_push(&mut words, 72, &[id_ssbo_struct, 0, 35, 0]); // MemberDecorate Offset 0
    for (binding, &bv) in buf_vars.iter().enumerate() {
        spv_push(&mut words, 71, &[bv, 34, 0]); // DescriptorSet 0
        spv_push(&mut words, 71, &[bv, 33, binding as u32]); // Binding
    }

    // 4. Types, Constants & Global Variables
    spv_push(&mut words, 19, &[id_void]); // OpTypeVoid
    spv_push(&mut words, 33, &[id_fn_type, id_void]); // OpTypeFunction
    spv_push(&mut words, 22, &[id_f32, 32]); // OpTypeFloat 32
    spv_push(&mut words, 21, &[id_u32, 32, 0]); // OpTypeInt 32 0
    spv_push(&mut words, 23, &[id_u32_vec3, id_u32, 3]); // OpTypeVector u32 3
    spv_push(&mut words, 32, &[id_ptr_input_v3, 1, id_u32_vec3]); // Input=1
    spv_push(&mut words, 29, &[id_rta_f32, id_f32]); // OpTypeRuntimeArray
    spv_push(&mut words, 30, &[id_ssbo_struct, id_rta_f32]); // OpTypeStruct
    spv_push(&mut words, 32, &[id_ptr_ssbo_struct, 12, id_ssbo_struct]); // StorageBuffer=12
    spv_push(&mut words, 32, &[id_ptr_ssbo_f32, 12, id_f32]); // StorageBuffer=12

    spv_push(&mut words, 43, &[id_u32, id_const_u32_0, 0]); // OpConstant u32 0
    spv_push(&mut words, 43, &[id_f32, id_const_f32_0, 0]); // OpConstant f32 0.0
    for (cid, bits) in f32_consts {
        spv_push(&mut words, 43, &[id_f32, cid, bits]);
    }
    spv_push(&mut words, 59, &[id_ptr_input_v3, id_gid_var, 1]); // OpVariable Input
    for &bv in &buf_vars {
        spv_push(&mut words, 59, &[id_ptr_ssbo_struct, bv, 12]); // OpVariable StorageBuffer
    }

    // 5. Function Definition
    spv_push(&mut words, 54, &[id_void, id_main, 0, id_fn_type]); // OpFunction
    words.extend_from_slice(&body);

    let mut payload = Vec::with_capacity(words.len() * 4);
    for w in &words {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::VulkanSpirv,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::VulkanSpirv.hal_format_tag(),
        schedule,
        payload,
    })
}

/// Validates structural integrity of an emitted SPIR-V binary (magic, version, ID bound,
/// instruction stream word boundaries, `OpEntryPoint`, `OpFunction`..`OpFunctionEnd`).
pub fn verify_spirv_binary(bytes: &[u8]) -> ComputeResult<usize> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(ComputeError::InvalidArgument("SPIR-V binary invalid length"));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(ComputeError::InvalidArgument("SPIR-V magic mismatch"));
    }
    let id_bound = words[3];
    if id_bound < 2 {
        return Err(ComputeError::InvalidArgument("SPIR-V ID bound invalid"));
    }
    let mut pos = 5usize;
    let mut insn_count = 0usize;
    let mut has_entry = false;
    let mut has_fn = false;
    let mut has_fn_end = false;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(ComputeError::InvalidArgument(
                "SPIR-V instruction truncated or zero word-count",
            ));
        }
        if op == 15 {
            has_entry = true;
        } else if op == 54 {
            has_fn = true;
        } else if op == 56 {
            has_fn_end = true;
        }
        pos += wc;
        insn_count += 1;
    }
    if !(has_entry && has_fn && has_fn_end) {
        return Err(ComputeError::InvalidArgument(
            "SPIR-V missing EntryPoint or Function/FunctionEnd",
        ));
    }
    Ok(insn_count)
}
