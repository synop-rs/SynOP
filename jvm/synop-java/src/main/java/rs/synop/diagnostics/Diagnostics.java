package rs.synop.diagnostics;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.charset.StandardCharsets;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDiagnostics;
import rs.synop.nativeabi.SynopNativeLib;
import rs.synop.safety.SynopException;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Layer 3b Deep Diagnostics Suite Java 23 Panama FFM facade covering 100% of
 * {@code cpp/include/synop/synop_c_diagnostics.h} (16/16 C99 ABI functions, 5/5 POD layouts,
 * real {@link java.lang.foreign.Linker#upcallStub} closures):
 * <ul>
 *   <li>{@link JacobianLens}: exact cyclic Jacobi SVD, matrix-free JVP/VJP spectral analysis, sensitivity maps</li>
 *   <li>{@link GradientChecker}: Forward 1st / Central 2nd / Richardson 4th scalar grad check,
 *       matrix-free VJP/JVP adjoint check, Hessian symmetry check</li>
 *   <li>{@link NormChecker}: exact 1D/2D tensor norms, sparsity, FP8 headroom, spectral norm &amp; stable rank</li>
 *   <li>{@link DiagnosticsSuite}: stateful RAII multi-layer observer + JSON / Markdown / SVG HTML exporters</li>
 * </ul>
 */
public final class Diagnostics {
    private Diagnostics() {}

    /** Scalar objective callback {@code f: R^n -> R} bridged to C99 {@code SynopDiagScalarFn}. */
    @FunctionalInterface
    public interface ScalarFn {
        double evaluate(double[] x);
    }

    /** Linear-map callback ({@code JVP}, {@code VJP}, or {@code HVP}) bridged to C99 {@code SynopDiagVecFn}. */
    @FunctionalInterface
    public interface VecFn {
        double[] apply(double[] v);
    }

    private static final MethodHandle SCALAR_UPCALL_TARGET = resolveScalarUpcallTarget();
    private static final MethodHandle VEC_UPCALL_TARGET = resolveVecUpcallTarget();

    private static MethodHandle resolveScalarUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    Diagnostics.class,
                    "scalarUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            ScalarFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static MethodHandle resolveVecUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    Diagnostics.class,
                    "vecUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            VecFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("restricted")
    private static int scalarUpcallTrampoline(
            ScalarFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment xPtr,
            long len,
            MemorySegment userData,
            MemorySegment outValPtr) {
        try {
            int n = Math.toIntExact(len);
            double[] x = n == 0
                    ? new double[0]
                    : xPtr.reinterpret((long) n * Double.BYTES).toArray(ValueLayout.JAVA_DOUBLE);
            double val = fn.evaluate(x);
            outValPtr.reinterpret(Double.BYTES).set(ValueLayout.JAVA_DOUBLE, 0L, val);
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable t) {
            errorSlot.compareAndSet(null, t);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    @SuppressWarnings("restricted")
    private static int vecUpcallTrampoline(
            VecFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment vPtr,
            long inLen,
            MemorySegment userData,
            MemorySegment outYPtr,
            long outLen) {
        try {
            int nIn = Math.toIntExact(inLen);
            int nOut = Math.toIntExact(outLen);
            double[] v = nIn == 0
                    ? new double[0]
                    : vPtr.reinterpret((long) nIn * Double.BYTES).toArray(ValueLayout.JAVA_DOUBLE);
            double[] y = fn.apply(v);
            if (y == null) {
                throw new IllegalArgumentException("VecFn returned null");
            }
            if (y.length != nOut) {
                throw new IllegalArgumentException(
                        "VecFn returned length " + y.length + ", expected " + nOut);
            }
            if (nOut > 0) {
                MemorySegment dst = outYPtr.reinterpret((long) nOut * Double.BYTES);
                MemorySegment.copy(y, 0, dst, ValueLayout.JAVA_DOUBLE, 0L, nOut);
            }
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable t) {
            errorSlot.compareAndSet(null, t);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    @SuppressWarnings("restricted")
    private static MemorySegment bindScalarUpcall(
            ScalarFn fn, AtomicReference<Throwable> errorSlot, Arena arena) {
        MethodHandle bound = MethodHandles.insertArguments(SCALAR_UPCALL_TARGET, 0, fn, errorSlot);
        return SynopNativeLib.linker().upcallStub(bound, NativeDiagnostics.SCALAR_FN, arena);
    }

    @SuppressWarnings("restricted")
    private static MemorySegment bindVecUpcall(
            VecFn fn, AtomicReference<Throwable> errorSlot, Arena arena) {
        MethodHandle bound = MethodHandles.insertArguments(VEC_UPCALL_TARGET, 0, fn, errorSlot);
        return SynopNativeLib.linker().upcallStub(bound, NativeDiagnostics.VEC_FN, arena);
    }

    private static <T> SynopResult<T> callbackOrNativeError(int status, AtomicReference<Throwable> errorSlot) {
        Throwable cbErr = errorSlot.get();
        if (cbErr != null) {
            return SynopResult.err(
                    SynopStatus.fromCode(status),
                    cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
        }
        return SynopResult.fromNativeError(status);
    }

    // =========================================================================
    // 1. JacobianLens (3 C99 ABI functions)
    // =========================================================================

    /**
     * Jacobian spectral analysis and input/output sensitivity diagnostics.
     */
    public static final class JacobianLens {
        private JacobianLens() {}

        /**
         * Exact cyclic Jacobi SVD spectral analysis of a row-major {@code outDim x inDim} Jacobian.
         */
        public static SynopResult<JacobianSpectrum> analyzeExactMatrix(
                double[] jacRowMajor, int outDim, int inDim) {
            if (jacRowMajor == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "jacRowMajor must not be null");
            }
            if (outDim <= 0 || inDim <= 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "outDim and inDim must be > 0");
            }
            long expected = (long) outDim * (long) inDim;
            if (jacRowMajor.length != expected) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "jacRowMajor length (" + jacRowMajor.length + ") != outDim*inDim (" + expected + ")");
            }
            try (Arena arena = Arena.ofConfined()) {
                int svCap = Math.min(outDim, inDim);
                MemorySegment jacSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, jacRowMajor);
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.JACOBIAN_SPECTRUM_INFO_LAYOUT);
                MemorySegment svSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, svCap);
                MemorySegment svLenSeg = arena.allocate(ValueLayout.JAVA_LONG);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_JACOBIAN_EXACT_MATRIX.invokeExact(
                        jacSeg, (long) outDim, (long) inDim, infoSeg, svSeg, (long) svCap, svLenSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                int svLen = Math.min(svCap, Math.toIntExact(svLenSeg.get(ValueLayout.JAVA_LONG, 0L)));
                double[] svs = svLen == 0
                        ? new double[0]
                        : svSeg.asSlice(0L, (long) svLen * Double.BYTES).toArray(ValueLayout.JAVA_DOUBLE);
                return SynopResult.ok(JacobianSpectrum.readFrom(infoSeg, svs));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Matrix-free randomized Hutchinson + subspace iteration Jacobian spectral analysis via
         * real Panama {@link java.lang.foreign.Linker#upcallStub} JVP/VJP closures.
         */
        public static SynopResult<JacobianSpectrum> analyzeMatrixFree(
                int inDim,
                int outDim,
                int powerIters,
                int topK,
                int hutchinsonProbes,
                long seed,
                VecFn jvpFn,
                VecFn vjpFn) {
            if (jvpFn == null || vjpFn == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "jvpFn and vjpFn must not be null");
            }
            if (inDim <= 0 || outDim <= 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "inDim and outDim must be > 0");
            }
            try (Arena arena = Arena.ofConfined()) {
                AtomicReference<Throwable> errorSlot = new AtomicReference<>();
                MemorySegment jvpStub = bindVecUpcall(jvpFn, errorSlot, arena);
                MemorySegment vjpStub = bindVecUpcall(vjpFn, errorSlot, arena);
                int svCap = Math.max(1, Math.min(Math.max(topK, 1), Math.min(inDim, outDim)));
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.JACOBIAN_SPECTRUM_INFO_LAYOUT);
                MemorySegment svSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, svCap);
                MemorySegment svLenSeg = arena.allocate(ValueLayout.JAVA_LONG);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_JACOBIAN_MATRIX_FREE.invokeExact(
                        (long) inDim,
                        (long) outDim,
                        (long) powerIters,
                        (long) topK,
                        (long) hutchinsonProbes,
                        seed,
                        jvpStub,
                        vjpStub,
                        MemorySegment.NULL,
                        infoSeg,
                        svSeg,
                        (long) svCap,
                        svLenSeg);
                if (status != SynopStatus.OK.code()) {
                    return callbackOrNativeError(status, errorSlot);
                }
                int svLen = Math.min(svCap, Math.toIntExact(svLenSeg.get(ValueLayout.JAVA_LONG, 0L)));
                double[] svs = svLen == 0
                        ? new double[0]
                        : svSeg.asSlice(0L, (long) svLen * Double.BYTES).toArray(ValueLayout.JAVA_DOUBLE);
                return SynopResult.ok(JacobianSpectrum.readFrom(infoSeg, svs));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Computes per-input column L2 sensitivities and per-output row L2 sensitivities of a
         * row-major {@code outDim x inDim} Jacobian.
         */
        public static SynopResult<JacobianSensitivity> sensitivity(
                double[] jacRowMajor, int outDim, int inDim) {
            if (jacRowMajor == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "jacRowMajor must not be null");
            }
            if (outDim <= 0 || inDim <= 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "outDim and inDim must be > 0");
            }
            long expected = (long) outDim * (long) inDim;
            if (jacRowMajor.length != expected) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "jacRowMajor length (" + jacRowMajor.length + ") != outDim*inDim (" + expected + ")");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment jacSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, jacRowMajor);
                MemorySegment inSensSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, inDim);
                MemorySegment outSensSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, outDim);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_JACOBIAN_SENSITIVITY.invokeExact(
                        jacSeg, (long) outDim, (long) inDim, inSensSeg, outSensSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new JacobianSensitivity(
                        inSensSeg.toArray(ValueLayout.JAVA_DOUBLE),
                        outSensSeg.toArray(ValueLayout.JAVA_DOUBLE)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // 2. GradientChecker (3 C99 ABI functions)
    // =========================================================================

    /**
     * Finite-difference scalar gradient checker, matrix-free VJP/JVP adjoint consistency test,
     * and Hessian symmetry verification via Panama {@link java.lang.foreign.Linker#upcallStub}.
     */
    public static final class GradientChecker {
        private GradientChecker() {}

        /**
         * Verifies an analytic scalar gradient against Forward 1st, Central 2nd, or Richardson 4th
         * finite differences using a Panama upcall closure for {@code f(x)}.
         */
        public static SynopResult<GradCheckResult> checkScalar(
                double[] x,
                double[] analyticGrad,
                FiniteDiffMethod method,
                double eps,
                double rtol,
                double atol,
                ScalarFn fFn) {
            if (x == null || analyticGrad == null || fFn == null || method == null) {
                return SynopResult.err(
                        SynopStatus.ERR_NULL_POINTER,
                        "x, analyticGrad, method, and fFn must not be null");
            }
            if (x.length != analyticGrad.length) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "x length (" + x.length + ") != analyticGrad length (" + analyticGrad.length + ")");
            }
            try (Arena arena = Arena.ofConfined()) {
                AtomicReference<Throwable> errorSlot = new AtomicReference<>();
                MemorySegment fStub = bindScalarUpcall(fFn, errorSlot, arena);
                int n = x.length;
                MemorySegment xSeg = n == 0
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, x);
                MemorySegment gradSeg = n == 0
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, analyticGrad);
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.GRAD_CHECK_INFO_LAYOUT);
                MemorySegment numGradSeg = n == 0
                        ? MemorySegment.NULL
                        : arena.allocate(ValueLayout.JAVA_DOUBLE, n);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_SCALAR.invokeExact(
                        xSeg,
                        (long) n,
                        gradSeg,
                        method.tag(),
                        eps,
                        rtol,
                        atol,
                        fStub,
                        MemorySegment.NULL,
                        infoSeg,
                        numGradSeg);
                if (status != SynopStatus.OK.code()) {
                    return callbackOrNativeError(status, errorSlot);
                }
                double[] numGrad = n == 0 ? new double[0] : numGradSeg.toArray(ValueLayout.JAVA_DOUBLE);
                return SynopResult.ok(GradCheckResult.readFrom(infoSeg, numGrad));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Matrix-free O(1) VJP/JVP adjoint consistency test verifying {@code <J v, u> == <v, J^T u>}.
         */
        public static SynopResult<AdjointCheckResult> checkAdjoint(
                int inDim,
                int outDim,
                int numProbes,
                double rtol,
                double atol,
                long seed,
                VecFn jvpFn,
                VecFn vjpFn) {
            if (jvpFn == null || vjpFn == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "jvpFn and vjpFn must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                AtomicReference<Throwable> errorSlot = new AtomicReference<>();
                MemorySegment jvpStub = bindVecUpcall(jvpFn, errorSlot, arena);
                MemorySegment vjpStub = bindVecUpcall(vjpFn, errorSlot, arena);
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.ADJOINT_CHECK_INFO_LAYOUT);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_ADJOINT.invokeExact(
                        (long) inDim,
                        (long) outDim,
                        (long) numProbes,
                        rtol,
                        atol,
                        seed,
                        jvpStub,
                        vjpStub,
                        MemorySegment.NULL,
                        infoSeg);
                if (status != SynopStatus.OK.code()) {
                    return callbackOrNativeError(status, errorSlot);
                }
                return SynopResult.ok(AdjointCheckResult.readFrom(infoSeg));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Matrix-free Hessian symmetry test verifying {@code <u, H v> == <v, H u>}.
         */
        public static SynopResult<AdjointCheckResult> checkHessianSymmetry(
                int dim,
                int numProbes,
                double rtol,
                double atol,
                long seed,
                VecFn hvpFn) {
            if (hvpFn == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "hvpFn must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                AtomicReference<Throwable> errorSlot = new AtomicReference<>();
                MemorySegment hvpStub = bindVecUpcall(hvpFn, errorSlot, arena);
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.ADJOINT_CHECK_INFO_LAYOUT);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_HESSIAN_SYMMETRY.invokeExact(
                        (long) dim,
                        (long) numProbes,
                        rtol,
                        atol,
                        seed,
                        hvpStub,
                        MemorySegment.NULL,
                        infoSeg);
                if (status != SynopStatus.OK.code()) {
                    return callbackOrNativeError(status, errorSlot);
                }
                return SynopResult.ok(AdjointCheckResult.readFrom(infoSeg));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // 3. NormChecker (1 C99 ABI function)
    // =========================================================================

    /**
     * Exact tensor norm, sparsity, FP8 E4M3 headroom, and optional 2D spectral norm diagnostics.
     */
    public static final class NormChecker {
        private NormChecker() {}

        /**
         * Computes exact norms on a 1D tensor (no 2D spectral norm / stable rank).
         */
        public static SynopResult<TensorNormMetrics> computeTensorNorms(float[] data) {
            return computeTensorNorms(data, 0, 0, 0);
        }

        /**
         * Computes exact norms and, when {@code rows > 0 && cols > 0}, power-iteration spectral
         * norm and stable rank on a row-major {@code rows x cols} tensor.
         */
        public static SynopResult<TensorNormMetrics> computeTensorNorms(
                float[] data, int rows, int cols, int powerIters) {
            if (data == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "data must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment dataSeg = data.length == 0
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
                MemorySegment infoSeg = arena.allocate(NativeDiagnostics.TENSOR_NORM_INFO_LAYOUT);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_TENSOR_NORMS.invokeExact(
                        dataSeg, (long) data.length, (long) rows, (long) cols, (long) powerIters, infoSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(TensorNormMetrics.readFrom(infoSeg));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // 4. DiagnosticsSuite RAII Handle (9 C99 ABI functions)
    // =========================================================================

    /**
     * RAII wrapper over {@code SynopDiagnosticsSuiteHandle} accumulating multi-layer norm health,
     * Jacobian spectra, gradient checks, and exporting RFC 8259 JSON, Markdown, and interactive
     * SVG HTML reports.
     */
    public static final class DiagnosticsSuite implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private DiagnosticsSuite(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        /**
         * Allocates a new native {@code SynopDiagnosticsSuiteHandle} for {@code modelName}.
         */
        public static SynopResult<DiagnosticsSuite> create(String modelName) {
            if (modelName == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "modelName must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment nameSeg = arena.allocateFrom(modelName, StandardCharsets.UTF_8);
                MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeDiagnostics.SYNOP_DIAG_SUITE_NEW.invokeExact(nameSeg, outHandle);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new DiagnosticsSuite(outHandle.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeDiagnostics.SYNOP_DIAG_SUITE_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        /**
         * Observes a layer's weights (and optional {@code grads} / {@code updates}) at {@code step},
         * updating online Welford baselines and returning per-layer health metrics.
         */
        public SynopResult<LayerHealthMetrics> observeLayer(
                long step,
                int pathId,
                String layerName,
                float[] weights,
                int rows,
                int cols,
                float[] grads,
                float[] updates,
                double clipThreshold) {
            if (layerName == null || weights == null) {
                return SynopResult.err(
                        SynopStatus.ERR_NULL_POINTER, "layerName and weights must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment nameSeg = arena.allocateFrom(layerName, StandardCharsets.UTF_8);
                MemorySegment wSeg = weights.length == 0
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_FLOAT, weights);
                MemorySegment gSeg = (grads == null || grads.length == 0)
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_FLOAT, grads);
                long gLen = grads == null ? 0L : grads.length;
                MemorySegment uSeg = (updates == null || updates.length == 0)
                        ? MemorySegment.NULL
                        : arena.allocateFrom(ValueLayout.JAVA_FLOAT, updates);
                long uLen = updates == null ? 0L : updates.length;
                MemorySegment outHealth = arena.allocate(NativeDiagnostics.LAYER_HEALTH_INFO_LAYOUT);

                int status = (int) NativeDiagnostics.SYNOP_DIAG_SUITE_OBSERVE_LAYER.invokeExact(
                        rawHandle(),
                        step,
                        pathId,
                        nameSeg,
                        wSeg,
                        (long) weights.length,
                        (long) rows,
                        (long) cols,
                        gSeg,
                        gLen,
                        uSeg,
                        uLen,
                        clipThreshold,
                        outHealth);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(LayerHealthMetrics.readFrom(outHealth));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Records a Jacobian spectrum summary into the suite snapshot.
         */
        public SynopResult<Void> recordJacobian(int pathId, String layerName, JacobianSpectrum spec) {
            if (layerName == null || spec == null) {
                return SynopResult.err(
                        SynopStatus.ERR_NULL_POINTER, "layerName and spec must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment nameSeg = arena.allocateFrom(layerName, StandardCharsets.UTF_8);
                MemorySegment specSeg = arena.allocate(NativeDiagnostics.JACOBIAN_SPECTRUM_INFO_LAYOUT);
                spec.writeInfoTo(specSeg);
                int status = (int) NativeDiagnostics.SYNOP_DIAG_SUITE_RECORD_JACOBIAN.invokeExact(
                        rawHandle(), pathId, nameSeg, specSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(null);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Records a gradient check summary into the suite snapshot.
         */
        public SynopResult<Void> recordGradCheck(
                int pathId, String name, GradCheckResult gradCheck, double rtol, double atol) {
            if (name == null || gradCheck == null) {
                return SynopResult.err(
                        SynopStatus.ERR_NULL_POINTER, "name and gradCheck must not be null");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment nameSeg = arena.allocateFrom(name, StandardCharsets.UTF_8);
                MemorySegment gcSeg = arena.allocate(NativeDiagnostics.GRAD_CHECK_INFO_LAYOUT);
                gradCheck.writeInfoTo(gcSeg);
                int status = (int) NativeDiagnostics.SYNOP_DIAG_SUITE_RECORD_GRAD_CHECK.invokeExact(
                        rawHandle(), pathId, nameSeg, gcSeg, rtol, atol);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(null);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /**
         * Exports the current suite snapshot as RFC 8259 JSON (2-pass native size query).
         */
        public SynopResult<String> exportJson() {
            return exportTwoPass(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_JSON);
        }

        /**
         * Exports the current suite snapshot as GitHub-Flavored Markdown (2-pass native size query).
         */
        public SynopResult<String> exportMarkdown() {
            return exportTwoPass(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_MARKDOWN);
        }

        /**
         * Exports the current suite snapshot as a self-contained interactive SVG HTML dashboard
         * (2-pass native size query).
         */
        public SynopResult<String> exportHtml() {
            return exportTwoPass(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_HTML);
        }

        /**
         * Queries whether the current suite snapshot contains any {@code Critical} finding.
         */
        public SynopResult<Boolean> hasCritical() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outCrit = arena.allocate(ValueLayout.JAVA_BYTE);
                int status = (int) NativeDiagnostics.SYNOP_DIAG_SUITE_HAS_CRITICAL.invokeExact(
                        rawHandle(), outCrit);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(outCrit.get(ValueLayout.JAVA_BYTE, 0L) != 0);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        private SynopResult<String> exportTwoPass(MethodHandle exportHandle) {
            Objects.requireNonNull(exportHandle, "exportHandle");
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment lenSeg = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) exportHandle.invokeExact(
                        rawHandle(), MemorySegment.NULL, 0L, lenSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                long required = lenSeg.get(ValueLayout.JAVA_LONG, 0L);
                if (required <= 1L) {
                    return SynopResult.ok("");
                }
                MemorySegment bufSeg = arena.allocate(required);
                status = (int) exportHandle.invokeExact(
                        rawHandle(), bufSeg, required, lenSeg);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                byte[] utf8 = bufSeg.asSlice(0L, required - 1L).toArray(ValueLayout.JAVA_BYTE);
                return SynopResult.ok(new String(utf8, StandardCharsets.UTF_8));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
