package rs.synop.compute;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Objects;
import rs.synop.compute.ComputeOps.ActivationOp;
import rs.synop.compute.ComputeOps.BinaryOp;
import rs.synop.compute.ComputeOps.CmpOp;
import rs.synop.compute.ComputeOps.EvtActivationKind;
import rs.synop.compute.ComputeOps.GgufScheme;
import rs.synop.compute.ComputeOps.InterpolateMode;
import rs.synop.compute.ComputeOps.KvCacheMode;
import rs.synop.compute.ComputeOps.LinearAttnMode;
import rs.synop.compute.ComputeOps.LossReduction;
import rs.synop.compute.ComputeOps.PadMode;
import rs.synop.compute.ComputeOps.UnaryMathOp;
import rs.synop.compute.ComputeOutputs.AelifStepOutput;
import rs.synop.compute.ComputeOutputs.BatchNorm2dOutput;
import rs.synop.compute.ComputeOutputs.BinaryBwdOutput;
import rs.synop.compute.ComputeOutputs.ConvBwdOutput;
import rs.synop.compute.ComputeOutputs.FastDctEncodeOutput;
import rs.synop.compute.ComputeOutputs.FlashAttnOutput;
import rs.synop.compute.ComputeOutputs.Fp8QuantizedWeight;
import rs.synop.compute.ComputeOutputs.FusedResidualRmsNormOutput;
import rs.synop.compute.ComputeOutputs.GatedBwdOutput;
import rs.synop.compute.ComputeOutputs.GroupInt4PackedWeight;
import rs.synop.compute.ComputeOutputs.GumbelSample;
import rs.synop.compute.ComputeOutputs.LayerNormOutput;
import rs.synop.compute.ComputeOutputs.LifStepOutput;
import rs.synop.compute.ComputeOutputs.LinearAttnOutput;
import rs.synop.compute.ComputeOutputs.LossGrad;
import rs.synop.compute.ComputeOutputs.LossTwoGrads;
import rs.synop.compute.ComputeOutputs.NormBwdOutput;
import rs.synop.compute.ComputeOutputs.RmsNormBwdOutput;
import rs.synop.compute.ComputeOutputs.RmsNormOutput;
import rs.synop.compute.ComputeOutputs.SdpaBwdOutput;
import rs.synop.compute.ComputeOutputs.SdpaOutput;
import rs.synop.compute.ComputeOutputs.SparseAttnOutput;
import rs.synop.compute.ComputeOutputs.SsmScanBwdOutput;
import rs.synop.compute.ComputeOutputs.SsmScanOutput;
import rs.synop.compute.ComputeOutputs.TdtDecodeOutput;
import rs.synop.compute.ComputeOutputs.TripletLossGrads;
import rs.synop.compute.ComputeOutputs.TttLinearStepOutput;
import rs.synop.compute.ComputeOutputs.ValueIndexPair;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCompute;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper covering 100% of SynOP Layer 1 Compute
 * ({@code synop_c_compute.h}, all 125 C99 symbols and 4 POD structs).
 */
public final class Compute {
    private Compute() {}

    // =========================================================================
    // 1. Integer Tensor Ingress / Readback Helpers (U32 & I32)
    // =========================================================================

    public static SynopResult<Tensor> tensorFromU32(int[] data, long[] dims) {
        return createIntTensor(NativeCompute.SYNOP_COMPUTE_TENSOR_FROM_U32, data, dims);
    }

    public static SynopResult<Tensor> tensorFromI32(int[] data, long[] dims) {
        return createIntTensor(NativeCompute.SYNOP_COMPUTE_TENSOR_FROM_I32, data, dims);
    }

    public static SynopResult<int[]> tensorToU32Array(Tensor tensor) {
        return copyIntTensor(NativeCompute.SYNOP_COMPUTE_TENSOR_COPY_U32, tensor);
    }

    public static SynopResult<int[]> tensorToI32Array(Tensor tensor) {
        return copyIntTensor(NativeCompute.SYNOP_COMPUTE_TENSOR_COPY_I32, tensor);
    }

    // =========================================================================
    // 2. Philox ComputeGenerator Factory
    // =========================================================================

    public static SynopResult<ComputeGenerator> newGenerator(long seed) {
        return ComputeGenerator.create(seed);
    }

    // =========================================================================
    // 3. Dtype Promotion & FlashAttention Dispatch
    // =========================================================================

    public static SynopResult<String> promoteDtypes(String dtypeA, String dtypeB) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment aSeg = dtypeA == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtypeA, StandardCharsets.UTF_8);
            MemorySegment bSeg = dtypeB == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtypeB, StandardCharsets.UTF_8);
            long cap = 64L;
            MemorySegment outBuf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCompute.SYNOP_COMPUTE_PROMOTE_DTYPES.invokeExact(
                    aSeg, bSeg, outBuf, cap, outLen);
            long neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && neededLen + 1L > cap) {
                cap = neededLen + 1L;
                outBuf = arena.allocate(cap);
                status = (int) NativeCompute.SYNOP_COMPUTE_PROMOTE_DTYPES.invokeExact(
                        aSeg, bSeg, outBuf, cap, outLen);
                neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = outBuf.asSlice(0L, neededLen).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> resolveFlashAttnVersion(
            int smMajor,
            int smMinor,
            String requestedVersion) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment reqSeg = requestedVersion == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(requestedVersion, StandardCharsets.UTF_8);
            long cap = 64L;
            MemorySegment outBuf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCompute.SYNOP_COMPUTE_RESOLVE_FLASH_ATTN_VERSION.invokeExact(
                    smMajor, smMinor, reqSeg, outBuf, cap, outLen);
            long neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && neededLen + 1L > cap) {
                cap = neededLen + 1L;
                outBuf = arena.allocate(cap);
                status = (int) NativeCompute.SYNOP_COMPUTE_RESOLVE_FLASH_ATTN_VERSION.invokeExact(
                        smMajor, smMinor, reqSeg, outBuf, cap, outLen);
                neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = outBuf.asSlice(0L, neededLen).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<FlashAttnOutput> dispatchFlashAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            boolean isCausal,
            float scale,
            long slidingWindow,
            float logitSoftcap,
            boolean hasSoftcap,
            String requestedVersion) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment reqSeg = requestedVersion == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(requestedVersion, StandardCharsets.UTF_8);
            MemorySegment outO = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLse = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outReceipt = arena.allocate(NativeCompute.FLASH_ATTN_RECEIPT_LAYOUT);
            int status = (int) NativeCompute.SYNOP_COMPUTE_DISPATCH_FLASH_ATTN.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    isCausal,
                    scale,
                    slidingWindow,
                    logitSoftcap,
                    hasSoftcap,
                    reqSeg,
                    outO,
                    outLse,
                    outReceipt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            FlashAttnReceipt receipt = new FlashAttnReceipt(
                    (int) NativeCompute.VH_FA_SM_ARCH.get(outReceipt, 0L),
                    ((byte) NativeCompute.VH_FA_USED_EXTERNAL_PORT.get(outReceipt, 0L)) != 0,
                    NativeCompute.readFixedCString(outReceipt, NativeCompute.OFF_FA_BACKEND_NAME, 48L),
                    NativeCompute.readFixedCString(outReceipt, NativeCompute.OFF_FA_VERSION, 48L),
                    NativeCompute.readFixedCString(outReceipt, NativeCompute.OFF_FA_ARCH_FAMILY, 32L));
            return SynopResult.ok(new FlashAttnOutput(
                    TensorBridge.wrap(outO.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outLse.get(ValueLayout.ADDRESS, 0L)),
                    receipt));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe
    // =========================================================================

    public static SynopResult<Tensor> binaryBroadcast(Tensor a, Tensor b, BinaryOp op) {
        Objects.requireNonNull(op, "op");
        return binaryBroadcast(a, b, op.code());
    }

    public static SynopResult<Tensor> binaryBroadcast(Tensor a, Tensor b, int opCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_BINARY_BROADCAST.invokeExact(
                    TensorBridge.unwrap(a), TensorBridge.unwrap(b), opCode, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> cmpBroadcast(Tensor a, Tensor b, CmpOp op) {
        Objects.requireNonNull(op, "op");
        return cmpBroadcast(a, b, op.code());
    }

    public static SynopResult<Tensor> cmpBroadcast(Tensor a, Tensor b, int opCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CMP_BROADCAST.invokeExact(
                    TensorBridge.unwrap(a), TensorBridge.unwrap(b), opCode, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> maskedFill(Tensor x, Tensor mask, float value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_MASKED_FILL.invokeExact(
                    TensorBridge.unwrap(x), TensorBridge.unwrap(mask), value, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> activation(Tensor x, ActivationOp op) {
        return activation(x, op, 0.0f, 0.0f);
    }

    public static SynopResult<Tensor> activation(Tensor x, ActivationOp op, float param1, float param2) {
        Objects.requireNonNull(op, "op");
        return activation(x, op.code(), param1, param2);
    }

    public static SynopResult<Tensor> activation(Tensor x, int opCode, float param1, float param2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ACTIVATION.invokeExact(
                    TensorBridge.unwrap(x), opCode, param1, param2, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> unaryMath(Tensor x, UnaryMathOp op) {
        return unaryMath(x, op, 0.0f, 0.0f);
    }

    public static SynopResult<Tensor> unaryMath(Tensor x, UnaryMathOp op, float param1, float param2) {
        Objects.requireNonNull(op, "op");
        return unaryMath(x, op.code(), param1, param2);
    }

    public static SynopResult<Tensor> unaryMath(Tensor x, int opCode, float param1, float param2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_UNARY_MATH.invokeExact(
                    TensorBridge.unwrap(x), opCode, param1, param2, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> swiglu(Tensor gate, Tensor up) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_SWIGLU, gate, up);
    }

    public static SynopResult<Tensor> geglu(Tensor gate, Tensor up) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_GEGLU, gate, up);
    }

    public static SynopResult<Tensor> prelu(Tensor x, Tensor weight) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_PRELU, x, weight);
    }

    public static SynopResult<Tensor> embedding(Tensor table, Tensor ids) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_EMBEDDING, table, ids);
    }

    public static SynopResult<Tensor> addBias(Tensor x, Tensor bias, long axis) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADD_BIAS.invokeExact(
                    TensorBridge.unwrap(x), TensorBridge.unwrap(bias), axis, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> dropout(Tensor x, float p, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_DROPOUT.invokeExact(
                    TensorBridge.unwrap(x), p, seed, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> applyAdditiveMask(Tensor scores, Tensor mask) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_APPLY_ADDITIVE_MASK, scores, mask);
    }

    public static SynopResult<Tensor> logSoftmaxMaskSafe(Tensor logits) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_LOG_SOFTMAX_MASK_SAFE, logits);
    }

    // =========================================================================
    // 5. Normalization Ops
    // =========================================================================

    public static SynopResult<RmsNormOutput> rmsnorm(Tensor x, Tensor weight, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outRstd = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_RMSNORM.invokeExact(
                    TensorBridge.unwrap(x), TensorBridge.unwrap(weight), eps, outY, outRstd);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RmsNormOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outRstd.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LayerNormOutput> layernorm(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outMean = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outRstd = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_LAYERNORM.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(gamma),
                    TensorBridge.unwrap(beta),
                    eps,
                    outY,
                    outMean,
                    outRstd);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LayerNormOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outMean.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outRstd.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LayerNormOutput> groupnorm(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            long numGroups,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outMean = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outRstd = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GROUPNORM.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(gamma),
                    TensorBridge.unwrap(beta),
                    numGroups,
                    eps,
                    outY,
                    outMean,
                    outRstd);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LayerNormOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outMean.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outRstd.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<BatchNorm2dOutput> batchnorm2d(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            Tensor runningMean,
            Tensor runningVar,
            boolean isTrain,
            float momentum,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outSavedMean = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outSavedRstd = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outNewMean = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outNewVar = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_BATCHNORM2D.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(gamma),
                    TensorBridge.unwrap(beta),
                    TensorBridge.unwrap(runningMean),
                    TensorBridge.unwrap(runningVar),
                    isTrain,
                    momentum,
                    eps,
                    outY,
                    outSavedMean,
                    outSavedRstd,
                    outNewMean,
                    outNewVar);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new BatchNorm2dOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outSavedMean.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outSavedRstd.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outNewMean.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outNewVar.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 6. Reductions & Shape / Index Ops
    // =========================================================================

    public static SynopResult<Tensor> sumDim(Tensor x, long dim, boolean keepdim) {
        return dimKeepdimOp(NativeCompute.SYNOP_COMPUTE_SUM_DIM, x, dim, keepdim);
    }

    public static SynopResult<Tensor> meanDim(Tensor x, long dim, boolean keepdim) {
        return dimKeepdimOp(NativeCompute.SYNOP_COMPUTE_MEAN_DIM, x, dim, keepdim);
    }

    public static SynopResult<Tensor> varDim(Tensor x, long dim, boolean unbiased, boolean keepdim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_VAR_DIM.invokeExact(
                    TensorBridge.unwrap(x), dim, unbiased, keepdim, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> logsumexpDim(Tensor x, long dim, boolean keepdim) {
        return dimKeepdimOp(NativeCompute.SYNOP_COMPUTE_LOGSUMEXP_DIM, x, dim, keepdim);
    }

    public static SynopResult<Tensor> argmaxDim(Tensor x, long dim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ARGMAX_DIM.invokeExact(
                    TensorBridge.unwrap(x), dim, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> cumsumDim(Tensor x, long dim, boolean reverse) {
        return dimKeepdimOp(NativeCompute.SYNOP_COMPUTE_CUMSUM_DIM, x, dim, reverse);
    }

    public static SynopResult<ValueIndexPair> topkDim(
            Tensor x,
            long k,
            long dim,
            boolean largest) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outValues = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outIndices = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_TOPK_DIM.invokeExact(
                    TensorBridge.unwrap(x), k, dim, largest, outValues, outIndices);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ValueIndexPair(
                    TensorBridge.wrap(outValues.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outIndices.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> catDim(List<Tensor> tensors, long dim) {
        return catDim(tensors == null ? null : tensors.toArray(Tensor[]::new), dim);
    }

    public static SynopResult<Tensor> catDim(Tensor[] tensors, long dim) {
        return tensorListDimOp(NativeCompute.SYNOP_COMPUTE_CAT_DIM, tensors, dim);
    }

    public static SynopResult<Tensor> stackDim(List<Tensor> tensors, long dim) {
        return stackDim(tensors == null ? null : tensors.toArray(Tensor[]::new), dim);
    }

    public static SynopResult<Tensor> stackDim(Tensor[] tensors, long dim) {
        return tensorListDimOp(NativeCompute.SYNOP_COMPUTE_STACK_DIM, tensors, dim);
    }

    public static SynopResult<Tensor> sliceDim(Tensor x, long dim, long start, long end) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SLICE_DIM.invokeExact(
                    TensorBridge.unwrap(x), dim, start, end, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> permuteNd(Tensor x, long[] perm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment permSeg = perm == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, perm);
            long permLen = perm == null ? 1L : perm.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_PERMUTE_ND.invokeExact(
                    TensorBridge.unwrap(x), permSeg, permLen, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> indexSelect(Tensor x, long dim, Tensor indices) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_INDEX_SELECT.invokeExact(
                    TensorBridge.unwrap(x), dim, TensorBridge.unwrap(indices), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> whereSelect(Tensor mask, Tensor x, Tensor y) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_WHERE_SELECT.invokeExact(
                    TensorBridge.unwrap(mask),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(y),
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> trilTriu(Tensor x, int diagonal, boolean upper) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_TRIL_TRIU.invokeExact(
                    TensorBridge.unwrap(x), diagonal, upper, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 7. Conv / Pool / Vision Ops
    // =========================================================================

    public static SynopResult<Tensor> conv1d(
            Tensor x,
            Tensor w,
            Tensor bias,
            long stride,
            long padding,
            long dilation,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV1D.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    TensorBridge.unwrap(bias),
                    stride,
                    padding,
                    dilation,
                    groups,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> conv2d(
            Tensor x,
            Tensor w,
            Tensor bias,
            long strideH,
            long strideW,
            long padH,
            long padW,
            long dilH,
            long dilW,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV2D.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    TensorBridge.unwrap(bias),
                    strideH,
                    strideW,
                    padH,
                    padW,
                    dilH,
                    dilW,
                    groups,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ValueIndexPair> maxPool2d(
            Tensor x,
            long kernelH,
            long kernelW,
            long strideH,
            long strideW,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outArgmax = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_MAX_POOL2D.invokeExact(
                    TensorBridge.unwrap(x),
                    kernelH,
                    kernelW,
                    strideH,
                    strideW,
                    padH,
                    padW,
                    outY,
                    outArgmax);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ValueIndexPair(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outArgmax.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> avgPool2d(
            Tensor x,
            long kernelH,
            long kernelW,
            long strideH,
            long strideW,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_AVG_POOL2D.invokeExact(
                    TensorBridge.unwrap(x),
                    kernelH,
                    kernelW,
                    strideH,
                    strideW,
                    padH,
                    padW,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> adaptiveAvgPool2d(Tensor x, long outH, long outW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAPTIVE_AVG_POOL2D.invokeExact(
                    TensorBridge.unwrap(x), outH, outW, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> interpolate2d(
            Tensor x,
            long outH,
            long outW,
            InterpolateMode mode,
            boolean alignCorners) {
        Objects.requireNonNull(mode, "mode");
        return interpolate2d(x, outH, outW, mode.code(), alignCorners);
    }

    public static SynopResult<Tensor> interpolate2d(
            Tensor x,
            long outH,
            long outW,
            int modeCode,
            boolean alignCorners) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_INTERPOLATE_2D.invokeExact(
                    TensorBridge.unwrap(x), outH, outW, modeCode, alignCorners, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> pad2d(
            Tensor x,
            long padLeft,
            long padRight,
            long padTop,
            long padBottom,
            PadMode mode) {
        Objects.requireNonNull(mode, "mode");
        return pad2d(x, padLeft, padRight, padTop, padBottom, mode.code());
    }

    public static SynopResult<Tensor> pad2d(
            Tensor x,
            long padLeft,
            long padRight,
            long padTop,
            long padBottom,
            int modeCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_PAD_2D.invokeExact(
                    TensorBridge.unwrap(x),
                    padLeft,
                    padRight,
                    padTop,
                    padBottom,
                    modeCode,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
    // =========================================================================

    public static SynopResult<SdpaOutput> sdpa(Tensor q, Tensor k, Tensor v, boolean isCausal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outO = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLse = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SDPA.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    isCausal,
                    outO,
                    outLse);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SdpaOutput(
                    TensorBridge.wrap(outO.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outLse.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> rope(Tensor x, float theta, long posOffset) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ROPE.invokeExact(
                    TensorBridge.unwrap(x), theta, posOffset, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SsmScanOutput> ssmScan(Tensor x, Tensor a, Tensor bIn, Tensor cOut) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outH = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SSM_SCAN.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(bIn),
                    TensorBridge.unwrap(cOut),
                    outY,
                    outH);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SsmScanOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outH.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> quantizedLinearQ4_0(
            Tensor x,
            float[] weightsF32,
            long outFeatures,
            long inFeatures) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wSeg = weightsF32 == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, weightsF32);
            long wLen = weightsF32 == null ? 1L : weightsF32.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_QUANTIZED_LINEAR_Q4_0.invokeExact(
                    TensorBridge.unwrap(x), wSeg, wLen, outFeatures, inFeatures, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LifStepOutput> lifStep(
            Tensor x,
            Tensor vPrev,
            float beta,
            float threshold) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVPre = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_LIF_STEP.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(vPrev),
                    beta,
                    threshold,
                    outSpikes,
                    outVNext,
                    outVPre);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LifStepOutput(
                    TensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outVPre.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<AelifParams> aelifParamsDefault() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeCompute.AELIF_PARAMS_LAYOUT);
            int status = (int) NativeCompute.SYNOP_COMPUTE_AELIF_PARAMS_DEFAULT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeAelifParams(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<AelifStepOutput> aelifStep(
            Tensor current,
            Tensor vPrev,
            Tensor wPrev,
            AelifParams params) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment paramsSeg = params == null
                    ? MemorySegment.NULL
                    : encodeAelifParams(arena, params);
            MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outWNext = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVPre = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_AELIF_STEP.invokeExact(
                    TensorBridge.unwrap(current),
                    TensorBridge.unwrap(vPrev),
                    TensorBridge.unwrap(wPrev),
                    paramsSeg,
                    outSpikes,
                    outVNext,
                    outWNext,
                    outVPre);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AelifStepOutput(
                    TensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outWNext.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outVPre.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> moeTopkPermute(Tensor x, Tensor srcTokens) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_MOE_TOPK_PERMUTE, x, srcTokens);
    }

    public static SynopResult<Tensor> moeUnpermuteCombine(
            Tensor expertOut,
            Tensor srcTokens,
            Tensor weights,
            long numTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_MOE_UNPERMUTE_COMBINE.invokeExact(
                    TensorBridge.unwrap(expertOut),
                    TensorBridge.unwrap(srcTokens),
                    TensorBridge.unwrap(weights),
                    numTokens,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Complex64[]> fft1d(Complex64[] input, boolean inverse) {
        try (Arena arena = Arena.ofConfined()) {
            long len = input == null ? 1L : input.length;
            MemorySegment inSeg = input == null
                    ? MemorySegment.NULL
                    : encodeComplexArray(arena, input);
            MemorySegment outSeg = arena.allocate(NativeCompute.COMPLEX64_LAYOUT, Math.max(len, 1L));
            int status = (int) NativeCompute.SYNOP_COMPUTE_FFT_1D.invokeExact(
                    inSeg, len, inverse, outSeg, len);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeComplexArray(outSeg, input == null ? 0 : input.length));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<TttLinearStepOutput> tttLinearInnerStep(
            Tensor xk,
            Tensor xv,
            Tensor xq,
            Tensor wFast,
            Tensor bFast,
            float[] eta,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment etaSeg = eta == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, eta);
            long etaLen = eta == null ? 1L : eta.length;
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outWNext = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outBNext = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_TTT_LINEAR_INNER_STEP.invokeExact(
                    TensorBridge.unwrap(xk),
                    TensorBridge.unwrap(xv),
                    TensorBridge.unwrap(xq),
                    TensorBridge.unwrap(wFast),
                    TensorBridge.unwrap(bFast),
                    etaSeg,
                    etaLen,
                    eps,
                    outY,
                    outWNext,
                    outBNext);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TttLinearStepOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outWNext.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outBNext.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 9. Loss Forward + Backward
    // =========================================================================

    public static SynopResult<LossGrad> crossEntropyFwdBwd(Tensor logits, Tensor targets) {
        return loss2In(NativeCompute.SYNOP_COMPUTE_CROSS_ENTROPY_FWD_BWD, logits, targets);
    }

    public static SynopResult<LossGrad> mseLossFwdBwd(Tensor pred, Tensor target) {
        return loss2In(NativeCompute.SYNOP_COMPUTE_MSE_LOSS_FWD_BWD, pred, target);
    }

    public static SynopResult<LossGrad> l1LossFwdBwd(Tensor pred, Tensor target) {
        return loss2In(NativeCompute.SYNOP_COMPUTE_L1_LOSS_FWD_BWD, pred, target);
    }

    public static SynopResult<LossGrad> huberLossFwdBwd(Tensor pred, Tensor target, float delta) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_HUBER_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(pred),
                    TensorBridge.unwrap(target),
                    delta,
                    outLoss,
                    outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossGrad(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossGrad> bceWithLogitsFwdBwd(Tensor logits, Tensor targets) {
        return loss2In(NativeCompute.SYNOP_COMPUTE_BCE_WITH_LOGITS_FWD_BWD, logits, targets);
    }

    public static SynopResult<LossGrad> klDivFwdBwd(Tensor logProbs, Tensor targetProbs) {
        return loss2In(NativeCompute.SYNOP_COMPUTE_KL_DIV_FWD_BWD, logProbs, targetProbs);
    }

    public static SynopResult<LossGrad> smoothL1LossFwdBwd(
            Tensor pred,
            Tensor target,
            float beta,
            LossReduction reduction) {
        Objects.requireNonNull(reduction, "reduction");
        return smoothL1LossFwdBwd(pred, target, beta, reduction.code());
    }

    public static SynopResult<LossGrad> smoothL1LossFwdBwd(
            Tensor pred,
            Tensor target,
            float beta,
            int reductionCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SMOOTH_L1_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(pred),
                    TensorBridge.unwrap(target),
                    beta,
                    reductionCode,
                    outLoss,
                    outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossGrad(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossGrad> nllLossFwdBwd(
            Tensor logProbs,
            Tensor targets,
            long ignoreIndex,
            LossReduction reduction) {
        Objects.requireNonNull(reduction, "reduction");
        return nllLossFwdBwd(logProbs, targets, ignoreIndex, reduction.code());
    }

    public static SynopResult<LossGrad> nllLossFwdBwd(
            Tensor logProbs,
            Tensor targets,
            long ignoreIndex,
            int reductionCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_NLL_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(logProbs),
                    TensorBridge.unwrap(targets),
                    ignoreIndex,
                    reductionCode,
                    outLoss,
                    outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossGrad(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10. Standalone Backward & Fused Optimizers
    // =========================================================================

    public static SynopResult<Tensor> unaryMathBwd(
            Tensor dy,
            Tensor x,
            UnaryMathOp op,
            float param1,
            float param2) {
        Objects.requireNonNull(op, "op");
        return unaryMathBwd(dy, x, op.code(), param1, param2);
    }

    public static SynopResult<Tensor> unaryMathBwd(
            Tensor dy,
            Tensor x,
            int opCode,
            float param1,
            float param2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_UNARY_MATH_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    opCode,
                    param1,
                    param2,
                    outDx);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NormBwdOutput> layernormBwd(
            Tensor dy,
            Tensor x,
            Tensor gamma,
            Tensor mean,
            Tensor rstd) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDgamma = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDbeta = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_LAYERNORM_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(gamma),
                    TensorBridge.unwrap(mean),
                    TensorBridge.unwrap(rstd),
                    outDx,
                    outDgamma,
                    outDbeta);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NormBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDgamma.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDbeta.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SdpaBwdOutput> sdpaBwd(
            Tensor doT,
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor o,
            Tensor lse,
            boolean isCausal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDq = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDk = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDv = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SDPA_BWD.invokeExact(
                    TensorBridge.unwrap(doT),
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(o),
                    TensorBridge.unwrap(lse),
                    isCausal,
                    outDq,
                    outDk,
                    outDv);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SdpaBwdOutput(
                    TensorBridge.wrap(outDq.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDk.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDv.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> adamwStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAMW_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(m),
                    TensorBridge.unwrap(v),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weightDecay,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> adamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            Tensor vMax,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            boolean decoupledWd,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAM_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(m),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(vMax),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weightDecay,
                    decoupledWd,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> sgdFusedStep(
            Tensor param,
            Tensor grad,
            Tensor vel,
            float lr,
            float momentum,
            float dampening,
            float weightDecay,
            boolean nesterov,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_SGD_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(vel),
                    lr,
                    momentum,
                    dampening,
                    weightDecay,
                    nesterov,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> l2NormSqF32(Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNormSq = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeCompute.SYNOP_COMPUTE_L2_NORM_SQ_F32.invokeExact(
                    TensorBridge.unwrap(x), outNormSq);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNormSq.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> scaleInplaceF32(Tensor dst, float scale) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_SCALE_INPLACE_F32.invokeExact(
                    TensorBridge.unwrap(dst), scale);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10b. Additional Fused Optimizers
    // =========================================================================

    public static SynopResult<Void> rmspropFusedStep(
            Tensor param,
            Tensor grad,
            Tensor v,
            Tensor buf,
            Tensor gAvg,
            float lr,
            float alpha,
            float eps,
            float weightDecay,
            float momentum,
            boolean centered) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_RMSPROP_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(buf),
                    TensorBridge.unwrap(gAvg),
                    lr,
                    alpha,
                    eps,
                    weightDecay,
                    momentum,
                    centered);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> adagradFusedStep(
            Tensor param,
            Tensor grad,
            Tensor sumSq,
            float lr,
            float lrDecay,
            float weightDecay,
            float eps,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAGRAD_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(sumSq),
                    lr,
                    lrDecay,
                    weightDecay,
                    eps,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> adadeltaFusedStep(
            Tensor param,
            Tensor grad,
            Tensor sqAvg,
            Tensor accDelta,
            float lr,
            float rho,
            float eps,
            float weightDecay) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADADELTA_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(sqAvg),
                    TensorBridge.unwrap(accDelta),
                    lr,
                    rho,
                    eps,
                    weightDecay);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> nadamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            float muT,
            float muNext,
            float prodMuT,
            float prodMuNext,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_NADAM_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(m),
                    TensorBridge.unwrap(v),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weightDecay,
                    muT,
                    muNext,
                    prodMuT,
                    prodMuNext,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> radamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            int step) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_RADAM_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(m),
                    TensorBridge.unwrap(v),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weightDecay,
                    step);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> lionFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            float lr,
            float beta1,
            float beta2,
            float weightDecay) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_LION_FUSED_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(m),
                    lr,
                    beta1,
                    beta2,
                    weightDecay);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> adafactorStep(
            Tensor param,
            Tensor grad,
            Tensor vRow,
            Tensor vCol,
            float lr,
            float beta2T,
            float eps1,
            float clipThreshold,
            float weightDecay) {
        try {
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAFACTOR_STEP.invokeExact(
                    TensorBridge.unwrap(param),
                    TensorBridge.unwrap(grad),
                    TensorBridge.unwrap(vRow),
                    TensorBridge.unwrap(vCol),
                    lr,
                    beta2T,
                    eps1,
                    clipThreshold,
                    weightDecay);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
    // =========================================================================

    public static SynopResult<Tensor> gatherDim(Tensor x, long dim, Tensor indices) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GATHER_DIM.invokeExact(
                    TensorBridge.unwrap(x), dim, TensorBridge.unwrap(indices), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> scatterAddDim(
            long[] outDims,
            long dim,
            Tensor indices,
            Tensor src) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = outDims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, outDims);
            long outRank = outDims == null ? 1L : outDims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SCATTER_ADD_DIM.invokeExact(
                    dimsSeg,
                    outRank,
                    dim,
                    TensorBridge.unwrap(indices),
                    TensorBridge.unwrap(src),
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ValueIndexPair> maxMinDim(
            Tensor x,
            long dim,
            boolean isMax,
            boolean keepdim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outValues = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outIndices = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_MAX_MIN_DIM.invokeExact(
                    TensorBridge.unwrap(x), dim, isMax, keepdim, outValues, outIndices);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ValueIndexPair(
                    TensorBridge.wrap(outValues.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outIndices.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> transpose12(Tensor x) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_TRANSPOSE_12, x);
    }

    public static SynopResult<Complex64[]> fft2d(
            Complex64[] input,
            long rows,
            long cols,
            boolean inverse) {
        if (rows < 0L || cols < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "fft2d rows/cols must be non-negative");
        }
        long expectedLen;
        try {
            expectedLen = Math.multiplyExact(rows, cols);
        } catch (ArithmeticException e) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows * cols overflow");
        }
        if (expectedLen > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "fft2d output exceeds int range");
        }
        try (Arena arena = Arena.ofConfined()) {
            long inputLen = input == null ? 1L : input.length;
            MemorySegment inSeg = input == null
                    ? MemorySegment.NULL
                    : encodeComplexArray(arena, input);
            MemorySegment outSeg = arena.allocate(
                    NativeCompute.COMPLEX64_LAYOUT, Math.max(expectedLen, 1L));
            int status = (int) NativeCompute.SYNOP_COMPUTE_FFT_2D.invokeExact(
                    inSeg, inputLen, rows, cols, inverse, outSeg, expectedLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeComplexArray(outSeg, (int) expectedLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> castF32ToBf16(Tensor x) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_CAST_F32_TO_BF16, x);
    }

    public static SynopResult<Tensor> castBf16ToF32(Tensor x) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_CAST_BF16_TO_F32, x);
    }

    public static SynopResult<Tensor> logSoftmax(Tensor x) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_LOG_SOFTMAX, x);
    }

    public static SynopResult<Tensor> conv3d(
            Tensor x,
            Tensor w,
            Tensor bias,
            long strideD,
            long strideH,
            long strideW,
            long padD,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV3D.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    TensorBridge.unwrap(bias),
                    strideD,
                    strideH,
                    strideW,
                    padD,
                    padH,
                    padW,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> convTranspose2d(
            Tensor x,
            Tensor w,
            Tensor bias,
            long strideH,
            long strideW,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV_TRANSPOSE2D.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    TensorBridge.unwrap(bias),
                    strideH,
                    strideW,
                    padH,
                    padW,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossGrad> ctcLossFwdBwd(
            Tensor logits,
            int[] targetsFlat,
            long[] targetLengths,
            int blank) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment targetsSeg = targetsFlat == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, targetsFlat);
            long targetsLen = targetsFlat == null ? 1L : targetsFlat.length;
            MemorySegment lengthsSeg = targetLengths == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, targetLengths);
            long batchSize = targetLengths == null ? 1L : targetLengths.length;
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CTC_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(logits),
                    targetsSeg,
                    targetsLen,
                    lengthsSeg,
                    batchSize,
                    blank,
                    outLoss,
                    outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossGrad(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossTwoGrads> cosineEmbeddingLossFwdBwd(
            Tensor x1,
            Tensor x2,
            Tensor ySign,
            float margin,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outDx1 = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDx2 = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_COSINE_EMBEDDING_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(x1),
                    TensorBridge.unwrap(x2),
                    TensorBridge.unwrap(ySign),
                    margin,
                    eps,
                    outLoss,
                    outDx1,
                    outDx2);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossTwoGrads(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outDx1.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDx2.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossTwoGrads> marginRankingLossFwdBwd(
            Tensor x1,
            Tensor x2,
            Tensor ySign,
            float margin) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outDx1 = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDx2 = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_MARGIN_RANKING_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(x1),
                    TensorBridge.unwrap(x2),
                    TensorBridge.unwrap(ySign),
                    margin,
                    outLoss,
                    outDx1,
                    outDx2);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossTwoGrads(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outDx1.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDx2.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<TripletLossGrads> tripletMarginLossFwdBwd(
            Tensor anchor,
            Tensor positive,
            Tensor negative,
            float margin,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outDa = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDp = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDn = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_TRIPLET_MARGIN_LOSS_FWD_BWD.invokeExact(
                    TensorBridge.unwrap(anchor),
                    TensorBridge.unwrap(positive),
                    TensorBridge.unwrap(negative),
                    margin,
                    eps,
                    outLoss,
                    outDa,
                    outDp,
                    outDn);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TripletLossGrads(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outDa.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDp.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDn.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10d. Additional Attention / Sequence / RNG Kernels
    // =========================================================================

    public static SynopResult<LinearAttnOutput> linearAttentionRecurrence(
            Tensor q,
            Tensor k,
            Tensor kErase,
            Tensor v,
            Tensor alpha,
            Tensor beta,
            Tensor initState,
            LinearAttnMode mode) {
        Objects.requireNonNull(mode, "mode");
        return linearAttentionRecurrence(q, k, kErase, v, alpha, beta, initState, mode.code());
    }

    public static SynopResult<LinearAttnOutput> linearAttentionRecurrence(
            Tensor q,
            Tensor k,
            Tensor kErase,
            Tensor v,
            Tensor alpha,
            Tensor beta,
            Tensor initState,
            int modeCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outState = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_LINEAR_ATTENTION_RECURRENCE.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(kErase),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(alpha),
                    TensorBridge.unwrap(beta),
                    TensorBridge.unwrap(initState),
                    modeCode,
                    outY,
                    outState);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LinearAttnOutput(
                    TensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outState.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SdpaOutput> flashAttnVarlen(
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor cuSeqlensQ,
            Tensor cuSeqlensK,
            float scale,
            boolean isCausal,
            long slidingWindow,
            float logitSoftcap,
            boolean hasSoftcap) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outO = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLse = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_FLASH_ATTN_VARLEN.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(cuSeqlensQ),
                    TensorBridge.unwrap(cuSeqlensK),
                    scale,
                    isCausal,
                    slidingWindow,
                    logitSoftcap,
                    hasSoftcap,
                    outO,
                    outLse);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SdpaOutput(
                    TensorBridge.wrap(outO.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outLse.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SdpaOutput> pagedAttentionSplitK(
            Tensor q,
            Tensor kCache,
            Tensor vCache,
            Tensor kScales,
            Tensor vScales,
            Tensor blockTables,
            Tensor contextLens,
            float scale,
            long numSplits,
            KvCacheMode kvMode,
            long slidingWindow,
            float logitSoftcap,
            boolean hasSoftcap) {
        Objects.requireNonNull(kvMode, "kvMode");
        return pagedAttentionSplitK(
                q, kCache, vCache, kScales, vScales, blockTables, contextLens,
                scale, numSplits, kvMode.code(), slidingWindow, logitSoftcap, hasSoftcap);
    }

    public static SynopResult<SdpaOutput> pagedAttentionSplitK(
            Tensor q,
            Tensor kCache,
            Tensor vCache,
            Tensor kScales,
            Tensor vScales,
            Tensor blockTables,
            Tensor contextLens,
            float scale,
            long numSplits,
            int kvModeCode,
            long slidingWindow,
            float logitSoftcap,
            boolean hasSoftcap) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outO = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLse = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_PAGED_ATTENTION_SPLITK.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(kCache),
                    TensorBridge.unwrap(vCache),
                    TensorBridge.unwrap(kScales),
                    TensorBridge.unwrap(vScales),
                    TensorBridge.unwrap(blockTables),
                    TensorBridge.unwrap(contextLens),
                    scale,
                    numSplits,
                    kvModeCode,
                    slidingWindow,
                    logitSoftcap,
                    hasSoftcap,
                    outO,
                    outLse);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SdpaOutput(
                    TensorBridge.wrap(outO.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outLse.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> parallelAssociativeScan(Tensor a, Tensor b) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_PARALLEL_ASSOCIATIVE_SCAN, a, b);
    }

    public static SynopResult<Tensor> randTensor(
            ComputeGenerator gen,
            long defaultSeed,
            long[] dims) {
        return rngTensorOp(NativeCompute.SYNOP_COMPUTE_RAND_TENSOR, gen, defaultSeed, dims);
    }

    public static SynopResult<Tensor> randnTensor(
            ComputeGenerator gen,
            long defaultSeed,
            long[] dims) {
        return rngTensorOp(NativeCompute.SYNOP_COMPUTE_RANDN_TENSOR, gen, defaultSeed, dims);
    }

    public static SynopResult<Tensor> bernoulliTensor(
            ComputeGenerator gen,
            long defaultSeed,
            Tensor probs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment genPtr = gen == null ? MemorySegment.NULL : gen.rawHandle();
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_BERNOULLI_TENSOR.invokeExact(
                    genPtr, defaultSeed, TensorBridge.unwrap(probs), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> multinomialRows(
            ComputeGenerator gen,
            long defaultSeed,
            float[] probs2d,
            long rows,
            long cols,
            long numSamples,
            boolean replacement) {
        if (rows < 0L || cols < 0L || numSamples < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "multinomial dimensions must be non-negative");
        }
        long outCap;
        try {
            outCap = Math.multiplyExact(rows, numSamples);
        } catch (ArithmeticException e) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows * numSamples overflow");
        }
        if (outCap > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "multinomial output exceeds int range");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment genPtr = gen == null ? MemorySegment.NULL : gen.rawHandle();
            MemorySegment probsSeg = probs2d == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, probs2d);
            long probsLen = probs2d == null ? 1L : probs2d.length;
            MemorySegment outIdx = arena.allocate(ValueLayout.JAVA_INT, Math.max(outCap, 1L));
            int status = (int) NativeCompute.SYNOP_COMPUTE_MULTINOMIAL_ROWS.invokeExact(
                    genPtr,
                    defaultSeed,
                    probsSeg,
                    probsLen,
                    rows,
                    cols,
                    numSamples,
                    replacement,
                    outIdx,
                    outCap);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int[] result = outCap == 0L
                    ? new int[0]
                    : outIdx.asSlice(0L, outCap * ValueLayout.JAVA_INT.byteSize()).toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(result);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GumbelSample> sampleGumbelMaxLogits(
            float[] logits,
            float temperature,
            boolean hasForbidden,
            int forbiddenToken,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment logitsSeg = logits == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logits);
            long logitsLen = logits == null ? 1L : logits.length;
            MemorySegment outToken = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outProb = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SAMPLE_GUMBEL_MAX_LOGITS.invokeExact(
                    logitsSeg,
                    logitsLen,
                    temperature,
                    hasForbidden,
                    forbiddenToken,
                    seed,
                    outToken,
                    outProb);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GumbelSample(
                    outToken.get(ValueLayout.JAVA_INT, 0L),
                    outProb.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10e. Core Backward Kernels
    // =========================================================================

    public static SynopResult<Tensor> activationBwd(
            Tensor dy,
            Tensor x,
            ActivationOp op,
            float param1,
            float param2) {
        Objects.requireNonNull(op, "op");
        return activationBwd(dy, x, op.code(), param1, param2);
    }

    public static SynopResult<Tensor> activationBwd(
            Tensor dy,
            Tensor x,
            int opCode,
            float param1,
            float param2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ACTIVATION_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    opCode,
                    param1,
                    param2,
                    outDx);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<BinaryBwdOutput> binaryBroadcastBwd(
            Tensor dy,
            Tensor a,
            Tensor b,
            BinaryOp op) {
        Objects.requireNonNull(op, "op");
        return binaryBroadcastBwd(dy, a, b, op.code());
    }

    public static SynopResult<BinaryBwdOutput> binaryBroadcastBwd(
            Tensor dy,
            Tensor a,
            Tensor b,
            int opCode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDa = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDb = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_BINARY_BROADCAST_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(b),
                    opCode,
                    outDa,
                    outDb);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new BinaryBwdOutput(
                    TensorBridge.wrap(outDa.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDb.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ConvBwdOutput> conv1dBwd(
            Tensor dy,
            Tensor x,
            Tensor w,
            boolean hasBias,
            long stride,
            long padding,
            long dilation,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDw = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDb = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV1D_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    hasBias,
                    stride,
                    padding,
                    dilation,
                    groups,
                    outDx,
                    outDw,
                    outDb);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ConvBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDw.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDb.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ConvBwdOutput> conv2dBwd(
            Tensor dy,
            Tensor x,
            Tensor w,
            boolean hasBias,
            long strideH,
            long strideW,
            long padH,
            long padW,
            long dilH,
            long dilW,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDw = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDb = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_CONV2D_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(w),
                    hasBias,
                    strideH,
                    strideW,
                    padH,
                    padW,
                    dilH,
                    dilW,
                    groups,
                    outDx,
                    outDw,
                    outDb);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ConvBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDw.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDb.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> embeddingBwd(Tensor dout, Tensor ids, long vocab) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDtable = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_EMBEDDING_BWD.invokeExact(
                    TensorBridge.unwrap(dout), TensorBridge.unwrap(ids), vocab, outDtable);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outDtable.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RmsNormBwdOutput> rmsnormBwd(
            Tensor dy,
            Tensor x,
            Tensor weight,
            Tensor rstd) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDweight = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_RMSNORM_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(weight),
                    TensorBridge.unwrap(rstd),
                    outDx,
                    outDweight);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RmsNormBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDweight.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NormBwdOutput> groupnormBwd(
            Tensor dy,
            Tensor x,
            Tensor gamma,
            Tensor mean,
            Tensor rstd,
            long numGroups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDgamma = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDbeta = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GROUPNORM_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(gamma),
                    TensorBridge.unwrap(mean),
                    TensorBridge.unwrap(rstd),
                    numGroups,
                    outDx,
                    outDgamma,
                    outDbeta);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NormBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDgamma.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDbeta.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> softmaxBwd(Tensor dy, Tensor y) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_SOFTMAX_BWD, dy, y);
    }

    public static SynopResult<Tensor> logSoftmaxBwd(Tensor dy, Tensor y) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_LOG_SOFTMAX_BWD, dy, y);
    }

    public static SynopResult<Tensor> ropeBwd(Tensor dy, float theta, long posOffset) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ROPE_BWD.invokeExact(
                    TensorBridge.unwrap(dy), theta, posOffset, outDx);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GatedBwdOutput> swigluBwd(Tensor dy, Tensor gate, Tensor up) {
        return gatedBwdOp(NativeCompute.SYNOP_COMPUTE_SWIGLU_BWD, dy, gate, up);
    }

    public static SynopResult<GatedBwdOutput> gegluBwd(Tensor dy, Tensor gate, Tensor up) {
        return gatedBwdOp(NativeCompute.SYNOP_COMPUTE_GEGLU_BWD, dy, gate, up);
    }

    public static SynopResult<SsmScanBwdOutput> ssmScanBwd(
            Tensor dy,
            Tensor x,
            Tensor a,
            Tensor bIn,
            Tensor cOut,
            Tensor hStates) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDx = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDa = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDb = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDc = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_SSM_SCAN_BWD.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(bIn),
                    TensorBridge.unwrap(cOut),
                    TensorBridge.unwrap(hStates),
                    outDx,
                    outDa,
                    outDb,
                    outDc);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SsmScanBwdOutput(
                    TensorBridge.wrap(outDx.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDa.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDb.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDc.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4
    // =========================================================================

    public static SynopResult<Fp8QuantizedWeight> quantizeFp8E4M3(Tensor w, boolean perChannel) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outFp8 = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outScale = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_QUANTIZE_FP8_E4M3.invokeExact(
                    TensorBridge.unwrap(w), perChannel, outFp8, outScale);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Fp8QuantizedWeight(
                    TensorBridge.wrap(outFp8.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outScale.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> fp8ScaledLinear(
            Tensor x,
            Tensor wFp8,
            Tensor wScale,
            boolean isE5m2,
            Tensor bias) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_FP8_SCALED_LINEAR.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(wFp8),
                    TensorBridge.unwrap(wScale),
                    isE5m2,
                    TensorBridge.unwrap(bias),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<FusedResidualRmsNormOutput> fusedResidualRmsNorm(
            Tensor residual,
            Tensor delta,
            Tensor weight,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRes = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outNormed = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_FUSED_RESIDUAL_RMSNORM.invokeExact(
                    TensorBridge.unwrap(residual),
                    TensorBridge.unwrap(delta),
                    TensorBridge.unwrap(weight),
                    eps,
                    outRes,
                    outNormed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FusedResidualRmsNormOutput(
                    TensorBridge.wrap(outRes.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outNormed.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> fusedSiluMul(Tensor gate, Tensor up) {
        return binaryTensorOp(NativeCompute.SYNOP_COMPUTE_FUSED_SILU_MUL, gate, up);
    }

    public static SynopResult<Tensor> ggufPackQ4K(Tensor w) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_GGUF_PACK_Q4_K, w);
    }

    public static SynopResult<Tensor> ggufPackQ8_0(Tensor w) {
        return unaryTensorOp(NativeCompute.SYNOP_COMPUTE_GGUF_PACK_Q8_0, w);
    }

    public static SynopResult<Tensor> ggufLinear(
            Tensor x,
            Tensor rawBlocks,
            long outFeatures,
            long inFeatures,
            GgufScheme scheme,
            Tensor bias) {
        if (scheme == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null scheme");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GGUF_LINEAR.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(rawBlocks),
                    outFeatures,
                    inFeatures,
                    scheme.code(),
                    TensorBridge.unwrap(bias),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GroupInt4PackedWeight> groupInt4Pack(
            Tensor w,
            long groupSize,
            boolean symmetric) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outQw = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outSc = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outQz = symmetric ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GROUP_INT4_PACK.invokeExact(
                    TensorBridge.unwrap(w),
                    groupSize,
                    symmetric,
                    outQw,
                    outSc,
                    outQz);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            Tensor qz = symmetric ? null : TensorBridge.wrap(outQz.get(ValueLayout.ADDRESS, 0L));
            return SynopResult.ok(new GroupInt4PackedWeight(
                    TensorBridge.wrap(outQw.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outSc.get(ValueLayout.ADDRESS, 0L)),
                    qz));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> groupInt4Linear(
            Tensor x,
            Tensor qweight,
            Tensor scales,
            Tensor qzeros,
            long groupSize,
            Tensor bias) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GROUP_INT4_LINEAR.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(qweight),
                    TensorBridge.unwrap(scales),
                    TensorBridge.unwrap(qzeros),
                    groupSize,
                    TensorBridge.unwrap(bias),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> ggufDequantize(
            Tensor rawBlocks,
            long outFeatures,
            long inFeatures,
            GgufScheme scheme) {
        if (scheme == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null scheme");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GGUF_DEQUANTIZE.invokeExact(
                    TensorBridge.unwrap(rawBlocks),
                    outFeatures,
                    inFeatures,
                    scheme.code(),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta
    // =========================================================================

    public static SynopResult<Tensor> gatedDeltaProductRecurrence(
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor a,
            Tensor b,
            Tensor aLog,
            Tensor dtBias,
            boolean allowNegEigval,
            Tensor stateInout) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_GATED_DELTAPRODUCT_RECURRENCE.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(b),
                    TensorBridge.unwrap(aLog),
                    TensorBridge.unwrap(dtBias),
                    (byte) (allowNegEigval ? 1 : 0),
                    TensorBridge.unwrap(stateInout),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> adalnRmsnorm(
            Tensor x,
            Tensor weight,
            Tensor scale,
            Tensor shift,
            float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADALN_RMSNORM.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(weight),
                    TensorBridge.unwrap(scale),
                    TensorBridge.unwrap(shift),
                    eps,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> adaptiveDeltaStateUpdate(
            Tensor state,
            Tensor proposal,
            Tensor gateLogits,
            Tensor baseAlphaRaw) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_COMPUTE_ADAPTIVE_DELTA_STATE_UPDATE.invokeExact(
                    TensorBridge.unwrap(state),
                    TensorBridge.unwrap(proposal),
                    TensorBridge.unwrap(gateLogits),
                    TensorBridge.unwrap(baseAlphaRaw),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
    //      TDT Transducer Loss/Decode & FAST DCT Action Codec
    // =========================================================================

    public static SynopResult<SparseAttnOutput> radialSpatiotemporalAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            long frames,
            long spatialTokens,
            long baseBandWidth,
            boolean causalTemporal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDensity = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeCompute.SYNOP_RADIAL_SPATIOTEMPORAL_ATTN.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    frames,
                    spatialTokens,
                    baseBandWidth,
                    (byte) (causalTemporal ? 1 : 0),
                    outHandle,
                    outDensity);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SparseAttnOutput(
                    TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)),
                    outDensity.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SparseAttnOutput> svg2SemanticBlockSparseAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            long numClusters,
            long topKClusters,
            long kmeansIters,
            boolean causal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDensity = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeCompute.SYNOP_SVG2_SEMANTIC_BLOCK_SPARSE_ATTN.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    numClusters,
                    topKClusters,
                    kmeansIters,
                    (byte) (causal ? 1 : 0),
                    outHandle,
                    outDensity);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SparseAttnOutput(
                    TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)),
                    outDensity.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> sageSmoothQuantAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            long blockSize,
            boolean causal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_SAGE_SMOOTH_QUANT_ATTN.invokeExact(
                    TensorBridge.unwrap(q),
                    TensorBridge.unwrap(k),
                    TensorBridge.unwrap(v),
                    blockSize,
                    (byte) (causal ? 1 : 0),
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> tdtTransducerForwardLoss(
            Tensor tokenLogits,
            Tensor durationLogits,
            int[] targetsFlat,
            long[] targetLengths,
            long[] inputLengths,
            long[] durations,
            int blankId) {
        if (targetLengths != null && inputLengths != null
                && targetLengths.length != inputLengths.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "targetLengths and inputLengths must have equal batch_size length");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment targetsSeg = (targetsFlat == null || targetsFlat.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, targetsFlat);
            long targetsLen = targetsFlat == null ? 0L : targetsFlat.length;
            MemorySegment targetLensSeg = (targetLengths == null || targetLengths.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, targetLengths);
            MemorySegment inputLensSeg = (inputLengths == null || inputLengths.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, inputLengths);
            long batchSize = targetLengths == null ? 0L : targetLengths.length;
            MemorySegment durationsSeg = (durations == null || durations.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, durations);
            long numDurations = durations == null ? 0L : durations.length;
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeCompute.SYNOP_TDT_TRANSDUCER_FORWARD_LOSS.invokeExact(
                    TensorBridge.unwrap(tokenLogits),
                    TensorBridge.unwrap(durationLogits),
                    targetsSeg,
                    targetsLen,
                    targetLensSeg,
                    inputLensSeg,
                    batchSize,
                    durationsSeg,
                    numDurations,
                    blankId,
                    outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<TdtDecodeOutput> tdtGreedyDecode(
            Tensor tokenLogits,
            Tensor durationLogits,
            long[] durations,
            int blankId,
            long maxSymbolsPerStep) {
        return tdtGreedyDecode(
                tokenLogits, durationLogits, durations, blankId, maxSymbolsPerStep, 256L, true);
    }

    public static SynopResult<TdtDecodeOutput> tdtGreedyDecode(
            Tensor tokenLogits,
            Tensor durationLogits,
            long[] durations,
            int blankId,
            long maxSymbolsPerStep,
            long initialCap,
            boolean includeTimestamps) {
        long cap = initialCap > 0L ? initialCap : 256L;
        if (cap > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "initialCap exceeds int range");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment durationsSeg = (durations == null || durations.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, durations);
            long numDurations = durations == null ? 0L : durations.length;
            MemorySegment outTokens = arena.allocate(ValueLayout.JAVA_INT, cap);
            MemorySegment outTs = includeTimestamps
                    ? arena.allocate(ValueLayout.JAVA_LONG, cap)
                    : MemorySegment.NULL;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outSkipped = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeCompute.SYNOP_TDT_GREEDY_DECODE.invokeExact(
                    TensorBridge.unwrap(tokenLogits),
                    TensorBridge.unwrap(durationLogits),
                    durationsSeg,
                    numDurations,
                    blankId,
                    maxSymbolsPerStep,
                    outTokens,
                    outTs,
                    cap,
                    outLen,
                    outSkipped);
            long emitted = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && emitted > cap) {
                if (emitted > Integer.MAX_VALUE) {
                    return SynopResult.err(
                            SynopStatus.ERR_INVALID_ARG,
                            "emitted token count exceeds int range: " + emitted);
                }
                cap = emitted;
                outTokens = arena.allocate(ValueLayout.JAVA_INT, cap);
                outTs = includeTimestamps
                        ? arena.allocate(ValueLayout.JAVA_LONG, cap)
                        : MemorySegment.NULL;
                status = (int) NativeCompute.SYNOP_TDT_GREEDY_DECODE.invokeExact(
                        TensorBridge.unwrap(tokenLogits),
                        TensorBridge.unwrap(durationLogits),
                        durationsSeg,
                        numDurations,
                        blankId,
                        maxSymbolsPerStep,
                        outTokens,
                        outTs,
                        cap,
                        outLen,
                        outSkipped);
                emitted = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long skipped = outSkipped.get(ValueLayout.JAVA_LONG, 0L);
            if (emitted == 0L) {
                return SynopResult.ok(new TdtDecodeOutput(new int[0], new long[0], skipped));
            }
            int[] tokArr = outTokens
                    .asSlice(0L, emitted * ValueLayout.JAVA_INT.byteSize())
                    .toArray(ValueLayout.JAVA_INT);
            long[] tsArr = includeTimestamps
                    ? outTs.asSlice(0L, emitted * ValueLayout.JAVA_LONG.byteSize())
                            .toArray(ValueLayout.JAVA_LONG)
                    : new long[0];
            return SynopResult.ok(new TdtDecodeOutput(tokArr, tsArr, skipped));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<FastDctEncodeOutput> fastDctActionEncode(
            Tensor actions,
            float scale,
            boolean returnCoeffs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTokens = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outCoeffs = returnCoeffs
                    ? arena.allocate(ValueLayout.ADDRESS)
                    : MemorySegment.NULL;
            int status = (int) NativeCompute.SYNOP_FAST_DCT_ACTION_ENCODE.invokeExact(
                    TensorBridge.unwrap(actions),
                    scale,
                    outTokens,
                    outCoeffs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            Tensor tokTensor = TensorBridge.wrap(outTokens.get(ValueLayout.ADDRESS, 0L));
            Tensor coeffTensor = returnCoeffs
                    ? TensorBridge.wrap(outCoeffs.get(ValueLayout.ADDRESS, 0L))
                    : null;
            return SynopResult.ok(new FastDctEncodeOutput(tokTensor, coeffTensor));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> fastDctActionDecode(Tensor tokens, float scale) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outActions = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_FAST_DCT_ACTION_DECODE.invokeExact(
                    TensorBridge.unwrap(tokens),
                    scale,
                    outActions);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outActions.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
    // =========================================================================

    public static SynopResult<Long> cuteSwizzleOffset(
            int bBits,
            int mBase,
            int sShift,
            long offset) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSwizzled = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCompute.SYNOP_CUTE_SWIZZLE_OFFSET.invokeExact(
                    bBits, mBase, sShift, offset, outSwizzled);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outSwizzled.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> evtMatmul(
            Tensor a,
            Tensor b,
            boolean transposeB,
            Tensor bias,
            Tensor residual,
            float alpha,
            float beta,
            EvtActivationKind activation,
            boolean roundBf16) {
        Objects.requireNonNull(activation, "activation");
        return evtMatmul(
                a, b, transposeB, bias, residual, alpha, beta, activation.code(), roundBf16);
    }

    public static SynopResult<Tensor> evtMatmul(
            Tensor a,
            Tensor b,
            boolean transposeB,
            Tensor bias,
            Tensor residual,
            float alpha,
            float beta,
            int activationKind,
            boolean roundBf16) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTensor = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_EVT_MATMUL.invokeExact(
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(b),
                    (byte) (transposeB ? 1 : 0),
                    TensorBridge.unwrap(bias),
                    TensorBridge.unwrap(residual),
                    alpha,
                    beta,
                    activationKind,
                    (byte) (roundBf16 ? 1 : 0),
                    outTensor);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outTensor.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SubCubicPlanResult> subCubicSelectPlan(long m, long n, long k) {
        return subCubicSelectPlan(m, n, k, null);
    }

    public static SynopResult<SubCubicPlanResult> subCubicSelectPlan(
            long m,
            long n,
            long k,
            SubCubicConfig config) {
        if (m < 0L || n < 0L || k < 0L) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "subCubicSelectPlan dimensions must be non-negative");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outPlan = arena.allocate(NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT);
            int status = (int) NativeCompute.SYNOP_SUBCUBIC_SELECT_PLAN.invokeExact(
                    m, n, k, cfgSeg, outPlan);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SubCubicPlanResult.fromNative(outPlan));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> subCubicMatmul(Tensor a, Tensor b) {
        return subCubicMatmul(a, b, null);
    }

    public static SynopResult<Tensor> subCubicMatmul(Tensor a, Tensor b, SubCubicConfig config) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outTensor = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_SUBCUBIC_MATMUL.invokeExact(
                    TensorBridge.unwrap(a),
                    TensorBridge.unwrap(b),
                    cfgSeg,
                    outTensor);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outTensor.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> subCubicMatmulSwiGluFused(
            Tensor x,
            Tensor wUp,
            Tensor wGate) {
        return subCubicMatmulSwiGluFused(x, wUp, wGate, null);
    }

    public static SynopResult<Tensor> subCubicMatmulSwiGluFused(
            Tensor x,
            Tensor wUp,
            Tensor wGate,
            SubCubicConfig config) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outTensor = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_SUBCUBIC_MATMUL_SWIGLU_FUSED.invokeExact(
                    TensorBridge.unwrap(x),
                    TensorBridge.unwrap(wUp),
                    TensorBridge.unwrap(wGate),
                    cfgSeg,
                    outTensor);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outTensor.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 11. Kernel Catalog & 331/331 Parity Witness
    // =========================================================================

    public static SynopResult<ComputeKernelCatalog> kernelCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeCompute.COMPUTE_KERNEL_CATALOG_LAYOUT);
            int status = (int) NativeCompute.SYNOP_COMPUTE_KERNEL_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComputeKernelCatalog(
                    (int) NativeCompute.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeCompute.VH_CAT_FLASH_ATTN_CUDA_SRC_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_AUDIO_VISION_3D_CUDA_SRC_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_DENSE_TENSOR_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_QUANTIZED_Q4_0_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_GENERATOR_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_GENERATOR_STATE_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_BROADCAST_PLAN_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_NUMERIC_STATUS_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_TYPED_TENSOR_FINITE_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_TYPED_TENSOR_MASK_SAFE_BYTES.get(out, 0L),
                    (int) NativeCompute.VH_CAT_CACHING_ALLOCATOR_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal Marshaling Helpers
    // =========================================================================

    private static SynopResult<Tensor> createIntTensor(MethodHandle fn, int[] data, long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(dataSeg, dataLen, dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<int[]> copyIntTensor(MethodHandle fn, Tensor tensor) {
        if (tensor == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null tensor");
        }
        SynopResult<Long> numelRes = tensor.numel();
        if (numelRes.isErr()) {
            return SynopResult.err(numelRes.error());
        }
        long n = numelRes.unwrap();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel exceeds int range: " + n);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, Math.max(n, 1L));
            int status = (int) fn.invokeExact(tensor.rawHandle(), outBuf, n);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int[] arr = n == 0L
                    ? new int[0]
                    : outBuf.asSlice(0L, n * ValueLayout.JAVA_INT.byteSize()).toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(arr);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> unaryTensorOp(MethodHandle fn, Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(TensorBridge.unwrap(x), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> binaryTensorOp(MethodHandle fn, Tensor a, Tensor b) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(
                    TensorBridge.unwrap(a), TensorBridge.unwrap(b), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> dimKeepdimOp(
            MethodHandle fn,
            Tensor x,
            long dim,
            boolean flag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(TensorBridge.unwrap(x), dim, flag, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> tensorListDimOp(
            MethodHandle fn,
            Tensor[] tensors,
            long dim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ptrArray;
            long count;
            if (tensors == null) {
                ptrArray = MemorySegment.NULL;
                count = 1L;
            } else {
                count = tensors.length;
                ptrArray = arena.allocate(ValueLayout.ADDRESS, Math.max(count, 1L));
                for (int i = 0; i < tensors.length; i++) {
                    ptrArray.setAtIndex(ValueLayout.ADDRESS, i, TensorBridge.unwrap(tensors[i]));
                }
            }
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(ptrArray, count, dim, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<LossGrad> loss2In(MethodHandle fn, Tensor a, Tensor b) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(
                    TensorBridge.unwrap(a), TensorBridge.unwrap(b), outLoss, outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossGrad(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> rngTensorOp(
            MethodHandle fn,
            ComputeGenerator gen,
            long defaultSeed,
            long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment genPtr = gen == null ? MemorySegment.NULL : gen.rawHandle();
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(genPtr, defaultSeed, dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<GatedBwdOutput> gatedBwdOp(
            MethodHandle fn,
            Tensor dy,
            Tensor gate,
            Tensor up) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDgate = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDup = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) fn.invokeExact(
                    TensorBridge.unwrap(dy),
                    TensorBridge.unwrap(gate),
                    TensorBridge.unwrap(up),
                    outDgate,
                    outDup);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GatedBwdOutput(
                    TensorBridge.wrap(outDgate.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outDup.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static AelifParams decodeAelifParams(MemorySegment seg) {
        return new AelifParams(
                (float) NativeCompute.VH_AELIF_C_MEM.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_G_LEAK.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_E_LEAK.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_V_THRESH.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_DELTA_T.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_V_PEAK.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_V_RESET.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_TAU_W.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_A_SUBTHRESH.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_B_SPIKE_ADAPT.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_DT.get(seg, 0L),
                (float) NativeCompute.VH_AELIF_EXP_CLAMP.get(seg, 0L));
    }

    private static MemorySegment encodeAelifParams(Arena arena, AelifParams p) {
        MemorySegment seg = arena.allocate(NativeCompute.AELIF_PARAMS_LAYOUT);
        NativeCompute.VH_AELIF_C_MEM.set(seg, 0L, p.cMem());
        NativeCompute.VH_AELIF_G_LEAK.set(seg, 0L, p.gLeak());
        NativeCompute.VH_AELIF_E_LEAK.set(seg, 0L, p.eLeak());
        NativeCompute.VH_AELIF_V_THRESH.set(seg, 0L, p.vThresh());
        NativeCompute.VH_AELIF_DELTA_T.set(seg, 0L, p.deltaT());
        NativeCompute.VH_AELIF_V_PEAK.set(seg, 0L, p.vPeak());
        NativeCompute.VH_AELIF_V_RESET.set(seg, 0L, p.vReset());
        NativeCompute.VH_AELIF_TAU_W.set(seg, 0L, p.tauW());
        NativeCompute.VH_AELIF_A_SUBTHRESH.set(seg, 0L, p.aSubthresh());
        NativeCompute.VH_AELIF_B_SPIKE_ADAPT.set(seg, 0L, p.bSpikeAdapt());
        NativeCompute.VH_AELIF_DT.set(seg, 0L, p.dt());
        NativeCompute.VH_AELIF_EXP_CLAMP.set(seg, 0L, p.expClamp());
        return seg;
    }

    private static MemorySegment encodeComplexArray(Arena arena, Complex64[] values) {
        long stride = NativeCompute.COMPLEX64_LAYOUT.byteSize();
        MemorySegment seg = arena.allocate(NativeCompute.COMPLEX64_LAYOUT, Math.max(values.length, 1L));
        for (int i = 0; i < values.length; i++) {
            Complex64 c = values[i];
            MemorySegment elem = seg.asSlice(i * stride, stride);
            NativeCompute.VH_COMPLEX64_RE.set(elem, 0L, c.re());
            NativeCompute.VH_COMPLEX64_IM.set(elem, 0L, c.im());
        }
        return seg;
    }

    private static Complex64[] decodeComplexArray(MemorySegment seg, int length) {
        long stride = NativeCompute.COMPLEX64_LAYOUT.byteSize();
        Complex64[] out = new Complex64[length];
        for (int i = 0; i < length; i++) {
            MemorySegment elem = seg.asSlice(i * stride, stride);
            out[i] = new Complex64(
                    (double) NativeCompute.VH_COMPLEX64_RE.get(elem, 0L),
                    (double) NativeCompute.VH_COMPLEX64_IM.get(elem, 0L));
        }
        return out;
    }
}
