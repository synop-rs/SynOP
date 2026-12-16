import {
  native,
  type CompileContextCheck,
  type InferredTensorMeta,
  type OpDescriptorInfo,
  type OpNumericPolicyInfo,
} from "./native.js";
import type { OpDetailsInfo, OpSchemaSlotCatalog } from "./native_wave_a.js";
export * from "./_opschema_generated.js";

export type {
  CompileContextCheck,
  InferredTensorMeta,
  OpDescriptorInfo,
  OpDetailsInfo,
  OpNumericPolicyInfo,
  OpSchemaSlotCatalog,
};

export const TOTAL_DEFINED_CORE_OPS: number = native.opschemaTotalDefinedCoreOps();

export function listOps(): OpDescriptorInfo[] {
  return native.opschemaListOps();
}

export function getOp(opcode: number): OpDescriptorInfo {
  return native.opschemaGetOp(opcode);
}

export function getOpByName(name: string): OpDescriptorInfo {
  return native.opschemaGetOpByName(name);
}

export function getNumericPolicy(opcode: number): OpNumericPolicyInfo {
  return native.opschemaGetNumericPolicy(opcode);
}

export function inferCoreOpMeta(
  opcode: number,
  inputShapes: readonly (readonly number[])[],
  inputDtypes: readonly string[],
): InferredTensorMeta[] {
  return native.opschemaInferCoreOpMeta(
    opcode,
    inputShapes.map((s) => [...s]),
    [...inputDtypes],
  );
}

export function checkCompileContext(opts?: {
  stance?: string;
  execMode?: string;
  sdpaPref?: string;
  flushDenormals?: boolean;
  frameCount?: number;
  accumCount?: number;
}): CompileContextCheck {
  return native.opschemaCheckCompileContext(
    opts?.stance ?? null,
    opts?.execMode ?? null,
    opts?.sdpaPref ?? null,
    opts?.flushDenormals ?? null,
    opts?.frameCount ?? null,
    opts?.accumCount ?? null,
  );
}

export function getOpDetails(opcode: number): OpDetailsInfo {
  return native.opschemaGetOpDetails(opcode);
}

export function opschemaSlotCatalog(): OpSchemaSlotCatalog {
  return native.opschemaSlotCatalog();
}
