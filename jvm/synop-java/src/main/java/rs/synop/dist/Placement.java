package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.OptionalInt;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopPlacementHandle}.
 */
public final class Placement implements AutoCloseable {
    /** Placement discriminant matching {@code SYNOP_PLACEMENT_*} constants. */
    public enum Kind {
        SHARD(NativeDist.SYNOP_PLACEMENT_SHARD),
        REPLICATE(NativeDist.SYNOP_PLACEMENT_REPLICATE),
        PARTIAL(NativeDist.SYNOP_PLACEMENT_PARTIAL);

        private final int code;

        Kind(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }

        public static Kind fromCode(int code) {
            return switch (code) {
                case NativeDist.SYNOP_PLACEMENT_SHARD -> SHARD;
                case NativeDist.SYNOP_PLACEMENT_REPLICATE -> REPLICATE;
                case NativeDist.SYNOP_PLACEMENT_PARTIAL -> PARTIAL;
                default -> throw new IllegalArgumentException("Unknown Placement kind code: " + code);
            };
        }
    }

    private final AtomicReference<MemorySegment> handle;

    private Placement(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Creates a {@code Placement::Shard(dim)} handle. */
    public static SynopResult<Placement> shard(int dim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_PLACEMENT_SHARD.invokeExact(dim, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Placement(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Creates a {@code Placement::Replicate} handle. */
    public static SynopResult<Placement> replicate() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_PLACEMENT_REPLICATE.invokeExact(outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Placement(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Creates a {@code Placement::Partial(reduceOp)} handle ({@code null} defaults to {@code "sum"};
     * valid values: {@code "sum"}, {@code "avg"}, {@code "mean"}, {@code "max"}, {@code "min"},
     * {@code "prod"}).
     */
    public static SynopResult<Placement> partial(String reduceOp) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment opSeg = reduceOp == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(reduceOp, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_PLACEMENT_PARTIAL.invokeExact(opSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Placement(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_PLACEMENT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Kind> kind() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outKind = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_PLACEMENT_KIND.invokeExact(rawHandle(), outKind);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(Kind.fromCode(outKind.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the shard axis if this placement is {@link Kind#SHARD}, otherwise {@link OptionalInt#empty()}. */
    public SynopResult<OptionalInt> shardDim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDim = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outIsShard = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeDist.SYNOP_DIST_PLACEMENT_SHARD_DIM.invokeExact(
                    rawHandle(), outDim, outIsShard);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            boolean isShard = outIsShard.get(ValueLayout.JAVA_BOOLEAN, 0L);
            return SynopResult.ok(isShard
                    ? OptionalInt.of(outDim.get(ValueLayout.JAVA_INT, 0L))
                    : OptionalInt.empty());
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
