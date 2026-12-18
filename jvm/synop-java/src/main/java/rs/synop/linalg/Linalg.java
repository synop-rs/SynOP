package rs.synop.linalg;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper covering 100% of SynOP Layer 2 Tensor, Linear Algebra,
 * Sparse Matrix &amp; Spatial/Graph primitives ({@code synop_c_tensor.h}, 58 symbols).
 */
public final class Linalg {
    private Linalg() {}

    // =========================================================================
    // 1. Einsum & Meta (4 symbols)
    // =========================================================================

    public static SynopResult<Tensor> einsum(String equation, Tensor... operands) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment eqSeg = equation == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(equation, StandardCharsets.UTF_8);
            MemorySegment opArray;
            long count;
            if (operands == null) {
                opArray = MemorySegment.NULL;
                count = 1L;
            } else {
                count = operands.length;
                opArray = arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < operands.length; i++) {
                    opArray.setAtIndex(
                            ValueLayout.ADDRESS,
                            i,
                            operands[i] == null ? MemorySegment.NULL : operands[i].rawHandle());
                }
            }
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_TENSOR_EINSUM.invokeExact(
                    eqSeg, opArray, count, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<EinsumSpecInfo> parseEinsumSpec(String equation, int[] operandRanks) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment eqSeg = equation == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(equation, StandardCharsets.UTF_8);
            MemorySegment ranksSeg = operandRanks == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, operandRanks);
            long numOperands = operandRanks == null ? 1L : operandRanks.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outInputCount = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeTensor.SYNOP_TENSOR_PARSE_EINSUM_SPEC.invokeExact(
                    eqSeg, ranksSeg, numOperands, MemorySegment.NULL, 0L, outLen, outInputCount);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            long inputCount = outInputCount.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new EinsumSpecInfo("", inputCount));
            }
            MemorySegment outBuf = arena.allocate(len + 1L);
            int status = (int) NativeTensor.SYNOP_TENSOR_PARSE_EINSUM_SPEC.invokeExact(
                    eqSeg, ranksSeg, numOperands, outBuf, len + 1L, outLen, outInputCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = outBuf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new EinsumSpecInfo(
                    new String(bytes, StandardCharsets.UTF_8),
                    outInputCount.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<TensorMetaInfo> tensorMetaInfo(Tensor tensor) {
        MemorySegment ptr = tensor == null ? MemorySegment.NULL : tensor.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeTensor.TENSOR_META_INFO_LAYOUT);
            int status = (int) NativeTensor.SYNOP_TENSOR_META_INFO.invokeExact(ptr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long[] dims = new long[5];
            long[] strides = new long[5];
            for (int i = 0; i < 5; i++) {
                dims[i] = (long) NativeTensor.VH_META_DIMS_ELEM.get(out, 0L, (long) i);
                strides[i] = (long) NativeTensor.VH_META_STRIDES_ELEM.get(out, 0L, (long) i);
            }
            return SynopResult.ok(new TensorMetaInfo(
                    dims,
                    strides,
                    (long) NativeTensor.VH_META_NUMEL.get(out, 0L),
                    (long) NativeTensor.VH_META_BYTE_OFFSET.get(out, 0L),
                    (long) NativeTensor.VH_META_BYTE_LEN.get(out, 0L),
                    (int) NativeTensor.VH_META_RANK.get(out, 0L),
                    (int) NativeTensor.VH_META_FLAGS.get(out, 0L),
                    ((byte) NativeTensor.VH_META_IS_CONTIGUOUS.get(out, 0L)) != 0,
                    ((byte) NativeTensor.VH_META_IS_CONJUGATED.get(out, 0L)) != 0,
                    ((byte) NativeTensor.VH_META_IS_NEGATED.get(out, 0L)) != 0,
                    NativeTensor.readFixedCString(out, NativeTensor.OFF_META_STORAGE_FORMAT, 64L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LinalgTelemetryInfo> telemetryCounters() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeTensor.LINALG_TELEMETRY_INFO_LAYOUT);
            int status = (int) NativeTensor.SYNOP_LINALG_TELEMETRY_COUNTERS.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LinalgTelemetryInfo(
                    (long) NativeTensor.VH_TELEM_CUSOLVER_HANDLE_CREATES.get(out, 0L),
                    (long) NativeTensor.VH_TELEM_CUSOLVER_SVD_CALLS.get(out, 0L),
                    (long) NativeTensor.VH_TELEM_GPU_KRYLOV_KERNEL_LAUNCHES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 2. Exact Linear Algebra (17 symbols)
    // =========================================================================

    public static SynopResult<Tensor> cholesky(Tensor a) {
        return cholesky(a, false);
    }

    public static SynopResult<Tensor> cholesky(Tensor a, boolean upper) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_CHOLESKY.invokeExact(
                    aPtr, upper, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LuDecomposition> lu(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        long initialCap = 64L;
        if (a != null && a.isValid()) {
            SynopResult<long[]> shapeRes = a.shape();
            if (shapeRes.isOk() && shapeRes.unwrap().length > 0 && shapeRes.unwrap()[0] > initialCap) {
                initialCap = shapeRes.unwrap()[0];
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outL = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outU = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outP = arena.allocate(ValueLayout.JAVA_INT, initialCap);
            MemorySegment outPLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outSign = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_LU.invokeExact(
                    aPtr, outL, outU, outP, initialCap, outPLen, outSign);
            long pLen = outPLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && pLen > initialCap) {
                outP = arena.allocate(ValueLayout.JAVA_INT, pLen);
                status = (int) NativeTensor.SYNOP_LINALG_LU.invokeExact(
                        aPtr, outL, outU, outP, pLen, outPLen, outSign);
                pLen = outPLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int[] pivots = outP.asSlice(0L, pLen * ValueLayout.JAVA_INT.byteSize())
                    .toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(new LuDecomposition(
                    NativeTensor.adoptTensorHandle(outL.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outU.get(ValueLayout.ADDRESS, 0L)),
                    pivots,
                    outSign.get(ValueLayout.JAVA_DOUBLE, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<QrDecomposition> qr(Tensor a, boolean fullMatrices) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outQ = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outR = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_QR.invokeExact(
                    aPtr, fullMatrices, outQ, outR);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new QrDecomposition(
                    NativeTensor.adoptTensorHandle(outQ.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outR.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<EighDecomposition> eigh(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVals = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVecs = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_EIGH.invokeExact(
                    aPtr, outVals, outVecs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new EighDecomposition(
                    NativeTensor.adoptTensorHandle(outVals.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outVecs.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SvdDecomposition> svd(Tensor a, boolean fullMatrices) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outU = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outS = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVt = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_SVD.invokeExact(
                    aPtr, fullMatrices, outU, outS, outVt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SvdDecomposition(
                    NativeTensor.adoptTensorHandle(outU.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outS.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outVt.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> solve(Tensor a, Tensor b) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        MemorySegment bPtr = b == null ? MemorySegment.NULL : b.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_SOLVE.invokeExact(
                    aPtr, bPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> triangularSolve(
            Tensor a,
            Tensor b,
            boolean upper,
            boolean unitDiagonal) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        MemorySegment bPtr = b == null ? MemorySegment.NULL : b.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_TRIANGULAR_SOLVE.invokeExact(
                    aPtr, bPtr, upper, unitDiagonal, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> inv(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_INV.invokeExact(aPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> pinv(Tensor a, double rcond) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_PINV.invokeExact(aPtr, rcond, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> det(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDet = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_DET.invokeExact(aPtr, outDet);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outDet.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SlogdetResult> slogdet(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeTensor.SLOGDET_RESULT_LAYOUT);
            int status = (int) NativeTensor.SYNOP_LINALG_SLOGDET.invokeExact(aPtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SlogdetResult(
                    (double) NativeTensor.VH_SLOGDET_SIGN.get(out, 0L),
                    (double) NativeTensor.VH_SLOGDET_LOGABSDET.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes Frobenius norm ({@code has_ord == false}). */
    public static SynopResult<Double> matrixNorm(Tensor a) {
        return matrixNorm(a, false, 0.0);
    }

    /** Computes p-norm / spectral norm with explicit order {@code ord}. */
    public static SynopResult<Double> matrixNorm(Tensor a, double ord) {
        return matrixNorm(a, true, ord);
    }

    private static SynopResult<Double> matrixNorm(Tensor a, boolean hasOrd, double ord) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_MATRIX_NORM.invokeExact(
                    aPtr, hasOrd, ord, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> nuclearNorm(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_NUCLEAR_NORM.invokeExact(aPtr, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> cond(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCond = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_COND.invokeExact(aPtr, outCond);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCond.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> matrixExp(Tensor a) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_MATRIX_EXP.invokeExact(aPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<MatrixSqrtResult> matrixSqrtSpd(Tensor a, double eps) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSqrt = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outInvSqrt = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_MATRIX_SQRT_SPD.invokeExact(
                    aPtr, eps, outSqrt, outInvSqrt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MatrixSqrtResult(
                    NativeTensor.adoptTensorHandle(outSqrt.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outInvSqrt.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> newtonSchulzOrthogonalize(Tensor g, int steps, double eps) {
        MemorySegment gPtr = g == null ? MemorySegment.NULL : g.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_NEWTON_SCHULZ_ORTHOGONALIZE.invokeExact(
                    gPtr, steps, eps, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 3. Krylov Iterative Solvers, Randomized Spectral Ops & Scaled/Grouped GEMM (6 symbols)
    // =========================================================================

    public static SynopResult<KrylovSolution> solveCg(
            Tensor a,
            Tensor b,
            int maxIters,
            double rtol,
            double atol) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        MemorySegment bPtr = b == null ? MemorySegment.NULL : b.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSol = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outStats = arena.allocate(NativeTensor.KRYLOV_STATS_LAYOUT);
            int status = (int) NativeTensor.SYNOP_LINALG_SOLVE_CG.invokeExact(
                    aPtr, bPtr, maxIters, rtol, atol, outSol, outStats);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KrylovSolution(
                    NativeTensor.adoptTensorHandle(outSol.get(ValueLayout.ADDRESS, 0L)),
                    decodeKrylovStats(outStats)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<KrylovSolution> solveGmres(
            Tensor a,
            Tensor b,
            int restartM,
            int maxIters,
            double rtol) {
        if (restartM < 0 || restartM > 0xFFFF) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "restartM must be in [0, 65535], got " + restartM);
        }
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        MemorySegment bPtr = b == null ? MemorySegment.NULL : b.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSol = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outStats = arena.allocate(NativeTensor.KRYLOV_STATS_LAYOUT);
            int status = (int) NativeTensor.SYNOP_LINALG_SOLVE_GMRES.invokeExact(
                    aPtr, bPtr, (short) restartM, maxIters, rtol, outSol, outStats);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KrylovSolution(
                    NativeTensor.adoptTensorHandle(outSol.get(ValueLayout.ADDRESS, 0L)),
                    decodeKrylovStats(outStats)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SvdDecomposition> randomizedSvd(
            Tensor a,
            int targetRank,
            int oversampling,
            int powerIterations,
            long seed) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outU = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outS = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVt = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_RANDOMIZED_SVD.invokeExact(
                    aPtr, targetRank, oversampling, powerIterations, seed, outU, outS, outVt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SvdDecomposition(
                    NativeTensor.adoptTensorHandle(outU.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outS.get(ValueLayout.ADDRESS, 0L)),
                    NativeTensor.adoptTensorHandle(outVt.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> hutchinsonTrace(Tensor a, int numSamples, long seed) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTrace = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeTensor.SYNOP_LINALG_HUTCHINSON_TRACE.invokeExact(
                    aPtr, numSamples, seed, outTrace);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTrace.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> scaledMm(
            Tensor a,
            Tensor b,
            float scaleA,
            float scaleB,
            String outDtype) {
        MemorySegment aPtr = a == null ? MemorySegment.NULL : a.rawHandle();
        MemorySegment bPtr = b == null ? MemorySegment.NULL : b.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtypeSeg = outDtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(outDtype, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_SCALED_MM.invokeExact(
                    aPtr, bPtr, scaleA, scaleB, dtypeSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> groupedMm(
            Tensor xPacked,
            Tensor[] expertWeights,
            int[] groupEnds,
            boolean transposeW) {
        MemorySegment xPtr = xPacked == null ? MemorySegment.NULL : xPacked.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wArray;
            long numExperts;
            if (expertWeights == null) {
                wArray = MemorySegment.NULL;
                numExperts = 1L;
            } else {
                numExperts = expertWeights.length;
                wArray = arena.allocate(ValueLayout.ADDRESS, numExperts);
                for (int i = 0; i < expertWeights.length; i++) {
                    wArray.setAtIndex(
                            ValueLayout.ADDRESS,
                            i,
                            expertWeights[i] == null ? MemorySegment.NULL : expertWeights[i].rawHandle());
                }
            }
            MemorySegment endsSeg = groupEnds == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, groupEnds);
            long numGroups = groupEnds == null ? 1L : groupEnds.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_LINALG_GROUPED_MM.invokeExact(
                    xPtr, wArray, numExperts, endsSeg, numGroups, transposeW, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 4. Sparse Matrix Factory Shortcuts (24 symbols owned by Csr/Coo/Csc/BsrMatrix)
    // =========================================================================

    public static SynopResult<CsrMatrix> csrFromDense(Tensor dense, float eps) {
        return CsrMatrix.fromDense(dense, eps);
    }

    public static SynopResult<CooMatrix> newCooMatrix(
            long rows,
            long cols,
            int[] rowIndices,
            int[] colIndices,
            float[] values) {
        return CooMatrix.create(rows, cols, rowIndices, colIndices, values);
    }

    public static SynopResult<CscMatrix> cscFromCsr(CsrMatrix csr) {
        return CscMatrix.fromCsr(csr);
    }

    public static SynopResult<BsrMatrix> newBsrMatrix(
            long blockRows,
            long blockCols,
            long blockR,
            long blockC,
            int[] rowPtr,
            int[] colIdx,
            float[] blocks) {
        return BsrMatrix.create(blockRows, blockCols, blockR, blockC, rowPtr, colIdx, blocks);
    }

    // =========================================================================
    // 5. Spatial & Graph Primitives (6 symbols)
    // =========================================================================

    public static SynopResult<KnnResult> knnSearch(Tensor points, Tensor queries, int k) {
        MemorySegment pPtr = points == null ? MemorySegment.NULL : points.rawHandle();
        MemorySegment qPtr = queries == null ? MemorySegment.NULL : queries.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTotal = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeTensor.SYNOP_SPATIAL_KNN_SEARCH.invokeExact(
                    pPtr, qPtr, k, MemorySegment.NULL, MemorySegment.NULL, 0L, outTotal);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long total = outTotal.get(ValueLayout.JAVA_LONG, 0L);
            if (total == 0L) {
                return SynopResult.ok(new KnnResult(new int[0], new float[0]));
            }
            if (total > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "knn total overflow: " + total);
            }
            MemorySegment outIndices = arena.allocate(ValueLayout.JAVA_INT, total);
            MemorySegment outDistsSq = arena.allocate(ValueLayout.JAVA_FLOAT, total);
            int status = (int) NativeTensor.SYNOP_SPATIAL_KNN_SEARCH.invokeExact(
                    pPtr, qPtr, k, outIndices, outDistsSq, total, outTotal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KnnResult(
                    outIndices.toArray(ValueLayout.JAVA_INT),
                    outDistsSq.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<RadiusNeighbor>> radiusSearch(
            Tensor points,
            Tensor queries,
            float radius) {
        MemorySegment pPtr = points == null ? MemorySegment.NULL : points.rawHandle();
        MemorySegment qPtr = queries == null ? MemorySegment.NULL : queries.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeTensor.SYNOP_SPATIAL_RADIUS_SEARCH.invokeExact(
                    pPtr, qPtr, radius, MemorySegment.NULL, 0L, outCount);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            if (count == 0L) {
                return SynopResult.ok(List.of());
            }
            if (count > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "radius neighbor overflow: " + count);
            }
            MemorySegment buf = arena.allocate(NativeTensor.RADIUS_NEIGHBOR_LAYOUT, count);
            int status = (int) NativeTensor.SYNOP_SPATIAL_RADIUS_SEARCH.invokeExact(
                    pPtr, qPtr, radius, buf, count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actual = Math.min(count, outCount.get(ValueLayout.JAVA_LONG, 0L));
            long stride = NativeTensor.RADIUS_NEIGHBOR_LAYOUT.byteSize();
            List<RadiusNeighbor> result = new ArrayList<>((int) actual);
            for (long i = 0L; i < actual; i++) {
                MemorySegment elem = buf.asSlice(i * stride, stride);
                result.add(new RadiusNeighbor(
                        (int) NativeTensor.VH_RADIUS_QUERY_IDX.get(elem, 0L),
                        (int) NativeTensor.VH_RADIUS_POINT_IDX.get(elem, 0L),
                        (double) NativeTensor.VH_RADIUS_DIST.get(elem, 0L)));
            }
            return SynopResult.ok(List.copyOf(result));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> ballQuery(
            Tensor points,
            Tensor queries,
            float radius,
            int maxSamples) {
        MemorySegment pPtr = points == null ? MemorySegment.NULL : points.rawHandle();
        MemorySegment qPtr = queries == null ? MemorySegment.NULL : queries.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTotal = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeTensor.SYNOP_SPATIAL_BALL_QUERY.invokeExact(
                    pPtr, qPtr, radius, maxSamples, MemorySegment.NULL, 0L, outTotal);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long total = outTotal.get(ValueLayout.JAVA_LONG, 0L);
            if (total == 0L) {
                return SynopResult.ok(new int[0]);
            }
            if (total > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "ballQuery total overflow: " + total);
            }
            MemorySegment outIndices = arena.allocate(ValueLayout.JAVA_INT, total);
            int status = (int) NativeTensor.SYNOP_SPATIAL_BALL_QUERY.invokeExact(
                    pPtr, qPtr, radius, maxSamples, outIndices, total, outTotal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outIndices.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> farthestPointSampling(
            Tensor points,
            int numSamples,
            int startIdx) {
        MemorySegment pPtr = points == null ? MemorySegment.NULL : points.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeTensor.SYNOP_SPATIAL_FARTHEST_POINT_SAMPLING.invokeExact(
                    pPtr, numSamples, startIdx, MemorySegment.NULL, 0L, outCount);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            if (count == 0L) {
                return SynopResult.ok(new int[0]);
            }
            if (count > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "FPS count overflow: " + count);
            }
            MemorySegment outIndices = arena.allocate(ValueLayout.JAVA_INT, count);
            int status = (int) NativeTensor.SYNOP_SPATIAL_FARTHEST_POINT_SAMPLING.invokeExact(
                    pPtr, numSamples, startIdx, outIndices, count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outIndices.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> scatterReduce(
            Tensor src,
            int[] dstIndices,
            int numDst,
            String reduceOp) {
        MemorySegment srcPtr = src == null ? MemorySegment.NULL : src.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dstSeg = dstIndices == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, dstIndices);
            long edgeCount = dstIndices == null ? 1L : dstIndices.length;
            MemorySegment opSeg = reduceOp == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(reduceOp, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPATIAL_SCATTER_REDUCE.invokeExact(
                    srcPtr, dstSeg, edgeCount, numDst, opSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> scatterSoftmax(
            Tensor edgeLogits,
            int[] dstIndices,
            int numDst) {
        MemorySegment logitsPtr = edgeLogits == null ? MemorySegment.NULL : edgeLogits.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dstSeg = dstIndices == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, dstIndices);
            long edgeCount = dstIndices == null ? 1L : dstIndices.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPATIAL_SCATTER_SOFTMAX.invokeExact(
                    logitsPtr, dstSeg, edgeCount, numDst, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 6. Full 45-Symbol Backend Catalog (1 symbol)
    // =========================================================================

    public static SynopResult<TensorBackendCatalog> backendCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeTensor.TENSOR_BACKEND_CATALOG_LAYOUT);
            int status = (int) NativeTensor.SYNOP_TENSOR_BACKEND_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TensorBackendCatalog(
                    (long) NativeTensor.VH_CAT_CUSOLVER_HANDLE_CREATES.get(out, 0L),
                    (long) NativeTensor.VH_CAT_CUSOLVER_SVD_CALLS.get(out, 0L),
                    (long) NativeTensor.VH_CAT_GPU_KRYLOV_KERNEL_LAUNCHES.get(out, 0L),
                    (int) NativeTensor.VH_CAT_CUSOLVER_VTABLE_BYTES.get(out, 0L),
                    (int) NativeTensor.VH_CAT_CSR_DEVICE_BUFFERS_BYTES.get(out, 0L),
                    (int) NativeTensor.VH_CAT_INLINE_SHAPE_STRIDES_BYTES.get(out, 0L),
                    (int) NativeTensor.VH_CAT_TENSOR_META_BYTES.get(out, 0L),
                    (int) NativeTensor.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    ((byte) NativeTensor.VH_CAT_LINALG_BACKENDS_REGISTERED.get(out, 0L)) != 0,
                    ((byte) NativeTensor.VH_CAT_SPARSE_SPATIAL_BACKENDS_REGISTERED.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal Decoders
    // =========================================================================

    private static KrylovStats decodeKrylovStats(MemorySegment seg) {
        return new KrylovStats(
                (double) NativeTensor.VH_KRYLOV_REL_RESIDUAL.get(seg, 0L),
                (int) NativeTensor.VH_KRYLOV_ITERATIONS.get(seg, 0L));
    }
}
