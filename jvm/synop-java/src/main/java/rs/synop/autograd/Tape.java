package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Reverse-mode Wengert autograd tape over {@code SynopTapeHandle}.
 */
public final class Tape implements AutoCloseable {
    /** Pair of tracked tensors returned by {@link #lifStep}. */
    public record LifStepOutput(TrackedTensor spikes, TrackedTensor vNext) implements AutoCloseable {
        @Override
        public void close() {
            if (spikes != null) {
                spikes.close();
            }
            if (vNext != null) {
                vNext.close();
            }
        }
    }

    private final AtomicReference<MemorySegment> handle;

    private Tape(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<Tape> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tape(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_TAPE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    private static MemorySegment ptr(TrackedTensor t) {
        return t == null ? MemorySegment.NULL : t.rawHandle();
    }

    private SynopResult<TrackedTensor> unary(MethodHandle mh, TrackedTensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) mh.invokeExact(rawHandle(), ptr(x), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<TrackedTensor> binary(MethodHandle mh, TrackedTensor a, TrackedTensor b) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) mh.invokeExact(rawHandle(), ptr(a), ptr(b), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<TapeLossNode> simpleLoss(MethodHandle mh, TrackedTensor pred, Tensor target) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAutograd.TAPE_LOSS_NODE_LAYOUT);
            int status = (int) mh.invokeExact(rawHandle(), ptr(pred), TensorBridge.unwrap(target), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readLossNode(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static TapeLossNode readLossNode(MemorySegment seg) {
        double loss = (double) NativeAutograd.VH_LOSS_NODE_LOSS.get(seg, 0L);
        int nodeId = (int) NativeAutograd.VH_LOSS_NODE_ID.get(seg, 0L);
        return new TapeLossNode(loss, nodeId);
    }

    // =========================================================================
    // Leaf & Differentiable Operations
    // =========================================================================

    public SynopResult<TrackedTensor> leaf(Tensor tensor, boolean requiresGrad) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_LEAF.invokeExact(
                    rawHandle(), TensorBridge.unwrap(tensor), requiresGrad, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> add(TrackedTensor a, TrackedTensor b) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_ADD, a, b);
    }

    public SynopResult<TrackedTensor> sub(TrackedTensor a, TrackedTensor b) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SUB, a, b);
    }

    public SynopResult<TrackedTensor> mul(TrackedTensor a, TrackedTensor b) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_MUL, a, b);
    }

    public SynopResult<TrackedTensor> div(TrackedTensor a, TrackedTensor b) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_DIV, a, b);
    }

    public SynopResult<TrackedTensor> scale(TrackedTensor x, float factor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_SCALE.invokeExact(
                    rawHandle(), ptr(x), factor, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> matmul(TrackedTensor a, TrackedTensor b, boolean transposeB) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_MATMUL.invokeExact(
                    rawHandle(), ptr(a), ptr(b), transposeB, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> addBias(TrackedTensor x, TrackedTensor bias, long axis) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_ADD_BIAS.invokeExact(
                    rawHandle(), ptr(x), ptr(bias), axis, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> reshape(TrackedTensor x, long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null || dims.length == 0
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 0L : dims.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_RESHAPE.invokeExact(
                    rawHandle(), ptr(x), dimsSeg, rank, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> permute(TrackedTensor x, long[] perm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment permSeg = perm == null || perm.length == 0
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, perm);
            long rank = perm == null ? 0L : perm.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_PERMUTE.invokeExact(
                    rawHandle(), ptr(x), permSeg, rank, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<TrackedTensor> catOrStack(MethodHandle mh, TrackedTensor[] tensors, long dim) {
        try (Arena arena = Arena.ofConfined()) {
            long count = tensors == null ? 0L : tensors.length;
            MemorySegment arr = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
            if (tensors != null) {
                for (int i = 0; i < tensors.length; i++) {
                    arr.setAtIndex(ValueLayout.ADDRESS, i, ptr(tensors[i]));
                }
            }
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) mh.invokeExact(rawHandle(), arr, count, dim, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> cat(TrackedTensor[] tensors, long dim) {
        return catOrStack(NativeAutograd.SYNOP_AUTOGRAD_TAPE_CAT, tensors, dim);
    }

    public SynopResult<TrackedTensor> stack(TrackedTensor[] tensors, long dim) {
        return catOrStack(NativeAutograd.SYNOP_AUTOGRAD_TAPE_STACK, tensors, dim);
    }

    public SynopResult<TrackedTensor> sumDim(TrackedTensor x, long dim, boolean keepdim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_SUM_DIM.invokeExact(
                    rawHandle(), ptr(x), dim, keepdim, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> meanDim(TrackedTensor x, long dim, boolean keepdim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_MEAN_DIM.invokeExact(
                    rawHandle(), ptr(x), dim, keepdim, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> rmsnorm(TrackedTensor x, TrackedTensor weight, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_RMSNORM.invokeExact(
                    rawHandle(), ptr(x), ptr(weight), eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> layernorm(
            TrackedTensor x, TrackedTensor gamma, TrackedTensor beta, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_LAYERNORM.invokeExact(
                    rawHandle(), ptr(x), ptr(gamma), ptr(beta), eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> groupnorm(
            TrackedTensor x, TrackedTensor gamma, TrackedTensor beta, long numGroups, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_GROUPNORM.invokeExact(
                    rawHandle(), ptr(x), ptr(gamma), ptr(beta), numGroups, eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> softmax(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SOFTMAX, x);
    }

    public SynopResult<TrackedTensor> logSoftmax(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_LOG_SOFTMAX, x);
    }

    public SynopResult<TrackedTensor> swiglu(TrackedTensor gate, TrackedTensor up) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SWIGLU, gate, up);
    }

    public SynopResult<TrackedTensor> sdpa(
            TrackedTensor q, TrackedTensor k, TrackedTensor v, boolean isCausal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_SDPA.invokeExact(
                    rawHandle(), ptr(q), ptr(k), ptr(v), isCausal, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> conv1d(
            TrackedTensor x,
            TrackedTensor w,
            TrackedTensor bias,
            long stride,
            long padding,
            long dilation,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_CONV1D.invokeExact(
                    rawHandle(), ptr(x), ptr(w), ptr(bias), stride, padding, dilation, groups, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> conv2d(
            TrackedTensor x,
            TrackedTensor w,
            TrackedTensor bias,
            long strideH,
            long strideW,
            long padH,
            long padW,
            long dilH,
            long dilW,
            long groups) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_CONV2D.invokeExact(
                    rawHandle(),
                    ptr(x),
                    ptr(w),
                    ptr(bias),
                    strideH,
                    strideW,
                    padH,
                    padW,
                    dilH,
                    dilW,
                    groups,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> maxPool2d(
            TrackedTensor x,
            long kernelH,
            long kernelW,
            long strideH,
            long strideW,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_MAX_POOL2D.invokeExact(
                    rawHandle(), ptr(x), kernelH, kernelW, strideH, strideW, padH, padW, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> avgPool2d(
            TrackedTensor x,
            long kernelH,
            long kernelW,
            long strideH,
            long strideW,
            long padH,
            long padW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_AVG_POOL2D.invokeExact(
                    rawHandle(), ptr(x), kernelH, kernelW, strideH, strideW, padH, padW, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> adaptiveAvgPool2d(TrackedTensor x, long outH, long outW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_ADAPTIVE_AVG_POOL2D.invokeExact(
                    rawHandle(), ptr(x), outH, outW, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<LifStepOutput> lifStep(
            TrackedTensor x, TrackedTensor vPrev, float beta, float threshold, float surrogateAlpha) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_LIF_STEP.invokeExact(
                    rawHandle(), ptr(x), ptr(vPrev), beta, threshold, surrogateAlpha, outSpikes, outVNext);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LifStepOutput(
                    new TrackedTensor(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                    new TrackedTensor(outVNext.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> ssmScan(
            TrackedTensor x, TrackedTensor a, TrackedTensor bIn, TrackedTensor cOut) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_SSM_SCAN.invokeExact(
                    rawHandle(), ptr(x), ptr(a), ptr(bIn), ptr(cOut), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> dropout(TrackedTensor x, float p, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_DROPOUT.invokeExact(
                    rawHandle(), ptr(x), p, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> relu(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_RELU, x);
    }

    public SynopResult<TrackedTensor> gelu(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_GELU, x);
    }

    public SynopResult<TrackedTensor> silu(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SILU, x);
    }

    public SynopResult<TrackedTensor> sigmoid(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SIGMOID, x);
    }

    public SynopResult<TrackedTensor> tanh(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_TANH, x);
    }

    public SynopResult<TrackedTensor> exp(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_EXP, x);
    }

    public SynopResult<TrackedTensor> log(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_LOG, x);
    }

    public SynopResult<TrackedTensor> sqrt(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SQRT, x);
    }

    public SynopResult<TrackedTensor> abs(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_ABS, x);
    }

    public SynopResult<TrackedTensor> neg(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_NEG, x);
    }

    public SynopResult<TrackedTensor> sin(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_SIN, x);
    }

    public SynopResult<TrackedTensor> cos(TrackedTensor x) {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_TAPE_COS, x);
    }

    public SynopResult<TrackedTensor> powScalar(TrackedTensor x, float p) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_POW_SCALAR.invokeExact(
                    rawHandle(), ptr(x), p, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TrackedTensor> clamp(TrackedTensor x, float lo, float hi) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_CLAMP.invokeExact(
                    rawHandle(), ptr(x), lo, hi, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrackedTensor(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Loss Functions
    // =========================================================================

    public SynopResult<TapeLossNode> crossEntropyLoss(TrackedTensor logits, Tensor targets) {
        return simpleLoss(NativeAutograd.SYNOP_AUTOGRAD_TAPE_CROSS_ENTROPY_LOSS, logits, targets);
    }

    public SynopResult<TapeLossNode> nllLoss(
            TrackedTensor logProbs,
            Tensor targets,
            boolean hasIgnoreIndex,
            int ignoreIndex,
            Reduction reduction) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAutograd.TAPE_LOSS_NODE_LAYOUT);
            int redTag = reduction == null ? Reduction.MEAN.tag() : reduction.tag();
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_NLL_LOSS.invokeExact(
                    rawHandle(),
                    ptr(logProbs),
                    TensorBridge.unwrap(targets),
                    hasIgnoreIndex,
                    ignoreIndex,
                    redTag,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readLossNode(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TapeLossNode> mseLoss(TrackedTensor pred, Tensor target) {
        return simpleLoss(NativeAutograd.SYNOP_AUTOGRAD_TAPE_MSE_LOSS, pred, target);
    }

    public SynopResult<TapeLossNode> l1Loss(TrackedTensor pred, Tensor target) {
        return simpleLoss(NativeAutograd.SYNOP_AUTOGRAD_TAPE_L1_LOSS, pred, target);
    }

    public SynopResult<TapeLossNode> huberLoss(TrackedTensor pred, Tensor target, float delta) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAutograd.TAPE_LOSS_NODE_LAYOUT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_HUBER_LOSS.invokeExact(
                    rawHandle(), ptr(pred), TensorBridge.unwrap(target), delta, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readLossNode(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TapeLossNode> smoothL1Loss(
            TrackedTensor pred, Tensor target, float beta, Reduction reduction) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAutograd.TAPE_LOSS_NODE_LAYOUT);
            int redTag = reduction == null ? Reduction.MEAN.tag() : reduction.tag();
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_SMOOTH_L1_LOSS.invokeExact(
                    rawHandle(), ptr(pred), TensorBridge.unwrap(target), beta, redTag, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readLossNode(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TapeLossNode> bceWithLogitsLoss(TrackedTensor logits, Tensor targets) {
        return simpleLoss(NativeAutograd.SYNOP_AUTOGRAD_TAPE_BCE_WITH_LOGITS_LOSS, logits, targets);
    }

    public SynopResult<TapeLossNode> klDivLoss(TrackedTensor logProbs, Tensor targetProbs) {
        return simpleLoss(NativeAutograd.SYNOP_AUTOGRAD_TAPE_KL_DIV_LOSS, logProbs, targetProbs);
    }

    // =========================================================================
    // Backward Passes
    // =========================================================================

    public SynopResult<GradStore> backward(TrackedTensor root, Tensor gradOut) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_BACKWARD.invokeExact(
                    rawHandle(), ptr(root), TensorBridge.unwrap(gradOut), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradStore(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<GradStore> backwardFromLoss(int lossNodeId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_TAPE_BACKWARD_FROM_LOSS.invokeExact(
                    rawHandle(), lossNodeId, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradStore(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
