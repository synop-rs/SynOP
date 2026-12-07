//! Automated 4-Language Cross-ABI Verification Suite (`cargo test -p synop-xtask`):
//! 1. C11 (`gcc -std=c11 -Wall -Wextra -Werror`) compiling & executing sizeof/alignof checks on `synop_abi.h`
//! 2. C++20 (`g++ -std=c++20 -Wall -Wextra -Werror`) compiling & executing checks on `synop_abi.h`
//! 3. Python 3 (`ctypes`) importing `synop_opschema.py` and asserting exact struct sizes & 46 opcodes
//! 4. Node.js (v20+) executing `synop_opschema.ts` constants/BigInt flags & asserting all 46 core ops match Rust SSOT

use std::path::PathBuf;
use std::process::Command;

use synop_opschema::ops::{linalg, ragged_embed};
use synop_opschema::{
    CoreOpTableView, DeviceCapabilitiesSummary, DeviceHandle, DeviceId, DeviceKind,
    ExecutionContext, FiveAxisNumericPolicy, SCHEMA_ABI_VERSION, SymDim, TensorShapeSpec,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn find_modern_node() -> Option<String> {
    if let Ok(home) = std::env::var("HOME") {
        let nvm_dir = PathBuf::from(home).join(".nvm/versions/node");
        if let Ok(entries) = std::fs::read_dir(&nvm_dir) {
            let mut versions: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            versions.sort();
            if let Some(latest) = versions.last() {
                let candidate = latest.join("bin/node");
                if candidate.exists() {
                    return Some(candidate.to_string_lossy().into_owned());
                }
            }
        }
    }
    if Command::new("node").arg("--version").output().is_ok() {
        return Some("node".to_string());
    }
    None
}

#[test]
fn test_cross_language_abi_c11_cpp20_python3_and_node_ts() {
    let root = repo_root();
    let inc_dir = root.join("generated/include");
    let py_dir = root.join("generated/python");
    let ts_file = root.join("generated/ts/synop_opschema.ts");
    let tmp = std::env::temp_dir();
    let pid = std::process::id();

    let core_ops: Vec<_> = CoreOpTableView::pin_core_op_table().ops.iter().collect();
    let core_op_count = core_ops.len();

    let rust_sizes = (
        core::mem::size_of::<DeviceId>(),
        core::mem::size_of::<DeviceHandle>(),
        core::mem::size_of::<ExecutionContext>(),
        core::mem::size_of::<SymDim>(),
        core::mem::size_of::<TensorShapeSpec>(),
        core::mem::size_of::<FiveAxisNumericPolicy>(),
        core::mem::size_of::<DeviceCapabilitiesSummary>(),
    );
    assert_eq!(rust_sizes, (4, 8, 32, 8, 72, 12, 88));

    // 1. C11 verification via gcc -std=c11 -Wall -Wextra -Werror
    let c_src = tmp.join(format!("synop_abi_check_{pid}.c"));
    let c_bin = tmp.join(format!("synop_abi_check_c11_{pid}"));
    std::fs::write(
        &c_src,
        format!(
            r#"#include <assert.h>
#include <stdio.h>
#include "synop_abi.h"
int main(void) {{
    assert(SYNOP_SCHEMA_ABI_VERSION == 0x{:08X}u);
    assert(SYNOP_CORE_OP_COUNT == {});
    assert(sizeof(SynopDeviceHandle) == {});
    assert(sizeof(SynopExecutionContext) == {});
    assert(sizeof(SynopSymDim) == {});
    assert(sizeof(SynopTensorShapeSpec) == {});
    assert(sizeof(SynopFiveAxisNumericPolicy) == {});
    assert(sizeof(SynopDeviceCapabilitiesSummary) == {});
    printf("C11 OK\n");
    return 0;
}}
"#,
            SCHEMA_ABI_VERSION,
            core_op_count,
            rust_sizes.1,
            rust_sizes.2,
            rust_sizes.3,
            rust_sizes.4,
            rust_sizes.5,
            rust_sizes.6
        ),
    )
    .unwrap();
    let out = Command::new("gcc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            inc_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .output()
        .expect("gcc must be installed");
    assert!(
        out.status.success(),
        "gcc C11 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run_c = Command::new(&c_bin).output().unwrap();
    assert!(run_c.status.success());

    // 2. C++20 verification via g++ -std=c++20 -Wall -Wextra -Werror
    let cpp_src = tmp.join(format!("synop_abi_check_{pid}.cpp"));
    let cpp_bin = tmp.join(format!("synop_abi_check_cpp20_{pid}"));
    std::fs::write(
        &cpp_src,
        format!(
            r#"#include <cassert>
#include <cstdio>
#include "synop_abi.h"
static_assert(SYNOP_SCHEMA_ABI_VERSION == 0x{:08X}u);
static_assert(SYNOP_CORE_OP_COUNT == {});
static_assert(sizeof(SynopDeviceHandle) == {});
static_assert(sizeof(SynopExecutionContext) == {});
static_assert(sizeof(SynopSymDim) == {});
static_assert(sizeof(SynopTensorShapeSpec) == {});
static_assert(sizeof(SynopFiveAxisNumericPolicy) == {});
static_assert(sizeof(SynopDeviceCapabilitiesSummary) == {});
int main() {{
    std::printf("CPP20 OK\n");
    return 0;
}}
"#,
            SCHEMA_ABI_VERSION,
            core_op_count,
            rust_sizes.1,
            rust_sizes.2,
            rust_sizes.3,
            rust_sizes.4,
            rust_sizes.5,
            rust_sizes.6
        ),
    )
    .unwrap();
    let out = Command::new("g++")
        .args([
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            inc_dir.to_str().unwrap(),
            cpp_src.to_str().unwrap(),
            "-o",
            cpp_bin.to_str().unwrap(),
        ])
        .output()
        .expect("g++ must be installed");
    assert!(
        out.status.success(),
        "g++ C++20 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run_cpp = Command::new(&cpp_bin).output().unwrap();
    assert!(run_cpp.status.success());

    // 3. Python3 ctypes verification
    let py_script = format!(
        r#"import sys, ctypes
sys.path.insert(0, r"{}")
import synop_opschema as m
assert m.SCHEMA_ABI_VERSION == 0x{:08X}
assert m.CORE_OP_COUNT == {}
assert len(m.OP_META_REGISTRY) == {}
assert ctypes.sizeof(m.DeviceHandle) == {}
assert ctypes.sizeof(m.ExecutionContext) == {}
assert ctypes.sizeof(m.TensorShapeSpec) == {}
assert ctypes.sizeof(m.FiveAxisNumericPolicy) == {}
assert ctypes.sizeof(m.DeviceCapabilitiesSummary) == {}
assert m.OpCode.SDPA == 0x{:04X}
assert m.OpCode.EMBEDDING_LOOKUP == 0x{:04X}
assert m.DeviceKind.TPU == {}
print("PY3 OK")
"#,
        py_dir.display(),
        SCHEMA_ABI_VERSION,
        core_op_count,
        core_op_count,
        rust_sizes.1,
        rust_sizes.2,
        rust_sizes.4,
        rust_sizes.5,
        rust_sizes.6,
        linalg::opcodes::SDPA.0,
        ragged_embed::opcodes::EMBEDDING_LOOKUP.0,
        DeviceKind::TPU.0,
    );
    let run_py = Command::new("python3")
        .args(["-c", &py_script])
        .output()
        .expect("python3 must be installed");
    assert!(
        run_py.status.success(),
        "python3 check failed: {}",
        String::from_utf8_lossy(&run_py.stderr)
    );

    // 4. Node.js runtime verification of `generated/ts/synop_opschema.ts`
    if let Some(node_bin) = find_modern_node() {
        let ts_raw = std::fs::read_to_string(&ts_file).unwrap();
        // Strip TS-only annotations (`export interface ... { ... }`, `: readonly CoreOpMeta[]`, `as const`, `export `)
        let mut js = String::new();
        let mut skipping_iface = false;
        for line in ts_raw.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("export interface ") {
                skipping_iface = true;
                continue;
            }
            if skipping_iface {
                if trimmed == "}" {
                    skipping_iface = false;
                }
                continue;
            }
            let cleaned = line
                .replace("export const ", "const ")
                .replace(": readonly CoreOpMeta[]", "")
                .replace(" as const", "");
            js.push_str(&cleaned);
            js.push('\n');
        }
        // Append runtime assertions matching Rust SSOT for EVERY single one of the 46 core ops!
        js.push_str(&format!(
            r#"
const assert = require('assert');
assert.strictEqual(SCHEMA_ABI_VERSION, 0x{:08X});
assert.strictEqual(CORE_OP_COUNT, {});
assert.strictEqual(CORE_OP_META.length, {});
assert.strictEqual(DeviceKind.CPU, {});
assert.strictEqual(DeviceKind.CUDA, {});
assert.strictEqual(DeviceKind.TPU, {});
assert.strictEqual(OpCode.SDPA, 0x{:04X});
assert.strictEqual(OpCode.EMBEDDING_LOOKUP, 0x{:04X});
"#,
            SCHEMA_ABI_VERSION,
            core_op_count,
            core_op_count,
            DeviceKind::CPU.0,
            DeviceKind::CUDA.0,
            DeviceKind::TPU.0,
            linalg::opcodes::SDPA.0,
            ragged_embed::opcodes::EMBEDDING_LOOKUP.0,
        ));
        for (idx, meta) in core_ops.iter().enumerate() {
            js.push_str(&format!(
                "assert.strictEqual(CORE_OP_META[{}].opcode, 0x{:04X});\nassert.strictEqual(CORE_OP_META[{}].qualifiedName, {:?});\nassert.strictEqual(CORE_OP_META[{}].flags, 0x{:08X}n);\n",
                idx,
                meta.opcode.0,
                idx,
                meta.qualified_name(),
                idx,
                meta.flags.0
            ));
        }
        js.push_str("console.log('NODE_TS OK', process.version);\n");

        let js_path = tmp.join(format!("synop_ts_check_{pid}.cjs"));
        std::fs::write(&js_path, js).unwrap();
        let run_node = Command::new(&node_bin).arg(&js_path).output().unwrap();
        let _ = std::fs::remove_file(&js_path);
        assert!(
            run_node.status.success(),
            "Node TS check ({node_bin}) failed: {}",
            String::from_utf8_lossy(&run_node.stderr)
        );

        // 5. Strict TypeScript static type check (`tsc --noEmit --strict`) via nvm Node 20 + npx
        let node_dir = PathBuf::from(&node_bin).parent().map(|p| p.to_path_buf());
        let npx_bin = node_dir
            .as_ref()
            .map(|p| p.join("npx"))
            .filter(|p| p.exists())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "npx".to_string());
        let mut tsc_cmd = Command::new(&npx_bin);
        if let Some(dir) = &node_dir {
            let cur_path = std::env::var("PATH").unwrap_or_default();
            tsc_cmd.env("PATH", format!("{}:{cur_path}", dir.display()));
        }
        if let Ok(tsc_out) = tsc_cmd
            .args([
                "--yes",
                "-p",
                "typescript",
                "tsc",
                "--noEmit",
                "--strict",
                "--target",
                "ES2022",
                "--module",
                "ESNext",
                ts_file.to_str().unwrap(),
            ])
            .output()
        {
            assert!(
                tsc_out.status.success(),
                "TypeScript strict tsc --noEmit failed: {}\n{}",
                String::from_utf8_lossy(&tsc_out.stdout),
                String::from_utf8_lossy(&tsc_out.stderr)
            );
        }
    }

    let _ = std::fs::remove_file(&c_src);
    let _ = std::fs::remove_file(&c_bin);
    let _ = std::fs::remove_file(&cpp_src);
    let _ = std::fs::remove_file(&cpp_bin);
}
