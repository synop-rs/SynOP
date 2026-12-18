package rs.synop.hal;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeHal;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopNumaSlabAllocatorHandle}.
 */
public final class NumaSlabAllocator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private NumaSlabAllocator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Creates a NUMA-aware slab & THP allocator handle pinned to {@code numaNode} (unsigned 16-bit). */
    public static SynopResult<NumaSlabAllocator> create(int numaNode) {
        if (numaNode < 0 || numaNode > 0xFFFF) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "numaNode out of uint16 range: " + numaNode);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_NEW.invokeExact(
                    (short) numaNode, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NumaSlabAllocator(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns {@code true} while this handle owns a live native allocator. */
    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    /** Returns the underlying native handle pointer, or {@link MemorySegment#NULL} if closed. */
    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Queries the allocator's target NUMA node ID. */
    public SynopResult<Integer> numaNode() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNode = arena.allocate(ValueLayout.JAVA_SHORT);
            int status = (int) NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_NUMA_NODE.invokeExact(
                    rawHandle(), outNode);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(Short.toUnsignedInt(outNode.get(ValueLayout.JAVA_SHORT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries the cumulative slab free-list cache hit counter. */
    public SynopResult<Long> cacheHits() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHits = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_CACHE_HITS.invokeExact(
                    rawHandle(), outHits);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outHits.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries the cumulative direct OS {@code mmap} counter. */
    public SynopResult<Long> osMmaps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outMmaps = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_OS_MMAPS.invokeExact(
                    rawHandle(), outMmaps);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outMmaps.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Performs a probe allocation of {@code bytes} under {@code hugePolicy} ({@code null} defaults
     * to {@code "default"}), reports backing metadata and updated allocator counters, then drops
     * the native buffer.
     */
    public SynopResult<SlabProbeInfo> probeAllocate(long bytes, String hugePolicy, boolean zeroInit) {
        if (bytes < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "bytes must be non-negative: " + bytes);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment policySeg = hugePolicy == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(hugePolicy, StandardCharsets.UTF_8);
            MemorySegment out = arena.allocate(NativeHal.SLAB_PROBE_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_NUMA_SLAB_ALLOCATOR_PROBE_ALLOCATE.invokeExact(
                    rawHandle(), bytes, policySeg, zeroInit, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SlabProbeInfo(
                    (long) NativeHal.VH_SLAB_BYTE_LEN.get(out, 0L),
                    (long) NativeHal.VH_SLAB_CACHE_HITS.get(out, 0L),
                    (long) NativeHal.VH_SLAB_OS_MMAPS.get(out, 0L),
                    NativeHal.readFixedCString(out, NativeHal.OFF_SLAB_BACKING, 64L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
