package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopSymEngineHandle} (symbolic shape engine).
 */
public final class SymEngine implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private SymEngine(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<SymEngine> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_SYM_ENGINE_NEW.invokeExact(outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SymEngine(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeGraph.SYNOP_SYM_ENGINE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Registers a bounded symbolic variable {@code [minVal, maxVal]} and returns its ID and expression handle. */
    public SynopResult<SymVar> newVar(String name, long minVal, long maxVal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment outVarId = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outExpr = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_SYM_ENGINE_NEW_VAR.invokeExact(
                    rawHandle(), nameSeg, minVal, maxVal, outVarId, outExpr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int varId = outVarId.get(ValueLayout.JAVA_INT, 0L);
            SymExpr expr = new SymExpr(outExpr.get(ValueLayout.ADDRESS, 0L));
            return SynopResult.ok(new SymVar(varId, expr));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Adds a lower-bound constraint {@code expr >= lb} to the symbolic engine. */
    public SynopResult<Void> addGeConstraint(SymExpr expr, long lb) {
        MemorySegment exprHandle = expr == null ? MemorySegment.NULL : expr.rawHandle();
        try {
            int status = (int) NativeGraph.SYNOP_SYM_ENGINE_ADD_GE_CONSTRAINT.invokeExact(
                    rawHandle(), exprHandle, lb);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes tight interval bounds {@code [minVal, maxVal]} for {@code expr}. */
    public SynopResult<SymBounds> boundsOf(SymExpr expr) {
        MemorySegment exprHandle = expr == null ? MemorySegment.NULL : expr.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeGraph.SYM_BOUNDS_LAYOUT);
            int status = (int) NativeGraph.SYNOP_SYM_ENGINE_BOUNDS_OF.invokeExact(
                    rawHandle(), exprHandle, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SymBounds(
                    (long) NativeGraph.VH_SYM_BOUNDS_MIN_VAL.get(out, 0L),
                    (long) NativeGraph.VH_SYM_BOUNDS_MAX_VAL.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Evaluates {@code expr} under the provided symbolic variable bindings. */
    public SynopResult<Long> eval(SymExpr expr, SymBinding... bindings) {
        MemorySegment exprHandle = expr == null ? MemorySegment.NULL : expr.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bindSeg;
            long numBindings;
            if (bindings == null) {
                bindSeg = MemorySegment.NULL;
                numBindings = 1L;
            } else {
                numBindings = bindings.length;
                if (numBindings == 0L) {
                    bindSeg = MemorySegment.NULL;
                } else {
                    long stride = NativeGraph.SYM_BINDING_LAYOUT.byteSize();
                    bindSeg = arena.allocate(NativeGraph.SYM_BINDING_LAYOUT, numBindings);
                    for (int i = 0; i < bindings.length; i++) {
                        SymBinding b = bindings[i];
                        if (b == null) {
                            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null SymBinding at index " + i);
                        }
                        long off = i * stride;
                        NativeGraph.VH_SYM_BINDING_VAR_ID.set(bindSeg, off, b.varId());
                        NativeGraph.VH_SYM_BINDING_VALUE.set(bindSeg, off, b.value());
                    }
                }
            }
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_SYM_ENGINE_EVAL.invokeExact(
                    rawHandle(), exprHandle, bindSeg, numBindings, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> eval(SymExpr expr, List<SymBinding> bindings) {
        return eval(expr, bindings == null ? null : bindings.toArray(SymBinding[]::new));
    }
}
