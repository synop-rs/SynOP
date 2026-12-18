package rs.synop.io;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeIo;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper covering 100% of SynOP Layer 2 Checkpoint &amp; Data I/O
 * ({@code synop_c_io.h}, 36 symbols).
 */
public final class SynopIo {
    private SynopIo() {}

    // =========================================================================
    // 1. Safetensors v1 (8 symbols: 2 here + 6 in SafetensorsBundle)
    // =========================================================================

    public static SynopResult<byte[]> serializeSafetensors(
            Map<String, Tensor> tensors,
            Map<String, String> metadata) {
        if (tensors == null) {
            return serializeSafetensors((String[]) null, null, null, null);
        }
        String[] names = new String[tensors.size()];
        Tensor[] handles = new Tensor[tensors.size()];
        int idx = 0;
        for (Map.Entry<String, Tensor> entry : tensors.entrySet()) {
            names[idx] = entry.getKey();
            handles[idx] = entry.getValue();
            idx++;
        }
        String[] metaKeys = null;
        String[] metaVals = null;
        if (metadata != null && !metadata.isEmpty()) {
            metaKeys = new String[metadata.size()];
            metaVals = new String[metadata.size()];
            int m = 0;
            for (Map.Entry<String, String> entry : metadata.entrySet()) {
                metaKeys[m] = entry.getKey();
                metaVals[m] = entry.getValue();
                m++;
            }
        }
        return serializeSafetensors(names, handles, metaKeys, metaVals);
    }

    public static SynopResult<byte[]> serializeSafetensors(
            String[] names,
            Tensor[] tensors,
            String[] metaKeys,
            String[] metaVals) {
        if (names != null && tensors != null && names.length != tensors.length) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "names and tensors length mismatch");
        }
        if ((metaKeys != null && metaVals != null && metaKeys.length != metaVals.length)
                || (metaKeys == null) != (metaVals == null)) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "metaKeys and metaVals mismatch");
        }
        try (Arena arena = Arena.ofConfined()) {
            long count = names != null ? names.length : (tensors != null ? tensors.length : 1L);
            MemorySegment nameArr = allocCStringArray(arena, names);
            MemorySegment tensorArr = allocTensorHandleArray(arena, tensors);
            long metaCount = metaKeys == null ? 0L : metaKeys.length;
            MemorySegment mkArr = metaCount == 0L ? MemorySegment.NULL : allocCStringArray(arena, metaKeys);
            MemorySegment mvArr = metaCount == 0L ? MemorySegment.NULL : allocCStringArray(arena, metaVals);

            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_SERIALIZE_SAFETENSORS.invokeExact(
                    nameArr, tensorArr, count, mkArr, mvArr, metaCount, MemorySegment.NULL, 0L, outLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            if (len > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "safetensors length overflow: " + len);
            }
            MemorySegment outBuf = arena.allocate(len);
            int status = (int) NativeIo.SYNOP_IO_SERIALIZE_SAFETENSORS.invokeExact(
                    nameArr, tensorArr, count, mkArr, mvArr, metaCount, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> saveSafetensors(
            Path path,
            Map<String, Tensor> tensors,
            Map<String, String> metadata) {
        return saveSafetensors(path == null ? null : path.toString(), tensors, metadata);
    }

    public static SynopResult<Void> saveSafetensors(
            String path,
            Map<String, Tensor> tensors,
            Map<String, String> metadata) {
        if (tensors == null) {
            return saveSafetensors(path, (String[]) null, null, null, null);
        }
        String[] names = new String[tensors.size()];
        Tensor[] handles = new Tensor[tensors.size()];
        int idx = 0;
        for (Map.Entry<String, Tensor> entry : tensors.entrySet()) {
            names[idx] = entry.getKey();
            handles[idx] = entry.getValue();
            idx++;
        }
        String[] metaKeys = null;
        String[] metaVals = null;
        if (metadata != null && !metadata.isEmpty()) {
            metaKeys = new String[metadata.size()];
            metaVals = new String[metadata.size()];
            int m = 0;
            for (Map.Entry<String, String> entry : metadata.entrySet()) {
                metaKeys[m] = entry.getKey();
                metaVals[m] = entry.getValue();
                m++;
            }
        }
        return saveSafetensors(path, names, handles, metaKeys, metaVals);
    }

    public static SynopResult<Void> saveSafetensors(
            String path,
            String[] names,
            Tensor[] tensors,
            String[] metaKeys,
            String[] metaVals) {
        if (names != null && tensors != null && names.length != tensors.length) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "names and tensors length mismatch");
        }
        if ((metaKeys != null && metaVals != null && metaKeys.length != metaVals.length)
                || (metaKeys == null) != (metaVals == null)) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "metaKeys and metaVals mismatch");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = path == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(path, StandardCharsets.UTF_8);
            long count = names != null ? names.length : (tensors != null ? tensors.length : 1L);
            MemorySegment nameArr = allocCStringArray(arena, names);
            MemorySegment tensorArr = allocTensorHandleArray(arena, tensors);
            long metaCount = metaKeys == null ? 0L : metaKeys.length;
            MemorySegment mkArr = metaCount == 0L ? MemorySegment.NULL : allocCStringArray(arena, metaKeys);
            MemorySegment mvArr = metaCount == 0L ? MemorySegment.NULL : allocCStringArray(arena, metaVals);
            int status = (int) NativeIo.SYNOP_IO_SAVE_SAFETENSORS.invokeExact(
                    pathSeg, nameArr, tensorArr, count, mkArr, mvArr, metaCount);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SafetensorsBundle> deserializeSafetensors(byte[] data) {
        return SafetensorsBundle.deserialize(data);
    }

    public static SynopResult<SafetensorsBundle> loadSafetensors(Path path) {
        return SafetensorsBundle.load(path);
    }

    // =========================================================================
    // 2. GGUF v3 Helpers & Factories (20 symbols: 3 here + 9 Writer + 8 File)
    // =========================================================================

    public static SynopResult<GgmlConstants> ggmlConstants() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeIo.GGML_CONSTANTS_LAYOUT);
            int status = (int) NativeIo.SYNOP_IO_GGML_CONSTANTS.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GgmlConstants(
                    (int) NativeIo.VH_GGML_F32.get(out, 0L),
                    (int) NativeIo.VH_GGML_F16.get(out, 0L),
                    (int) NativeIo.VH_GGML_BF16.get(out, 0L),
                    (int) NativeIo.VH_GGML_Q4_0.get(out, 0L),
                    (int) NativeIo.VH_GGML_Q8_0.get(out, 0L),
                    (int) NativeIo.VH_GGML_Q4_K.get(out, 0L),
                    (int) NativeIo.VH_GGML_Q5_K.get(out, 0L),
                    (int) NativeIo.VH_GGML_Q6_K.get(out, 0L),
                    (int) NativeIo.VH_GGML_IQ2_XXS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Optional<String>> ggmlTypeToStorageFormat(int ggmlType) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int probeStatus = (int) NativeIo.SYNOP_IO_GGML_TYPE_TO_STORAGE_FORMAT.invokeExact(
                    ggmlType, MemorySegment.NULL, 0L, outLen, outFound);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(Optional.empty());
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(Optional.of(""));
            }
            MemorySegment buf = arena.allocate(len + 1L);
            int status = (int) NativeIo.SYNOP_IO_GGML_TYPE_TO_STORAGE_FORMAT.invokeExact(
                    ggmlType, buf, len + 1L, outLen, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = buf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(Optional.of(new String(bytes, StandardCharsets.UTF_8)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OptionalLong> ggmlTensorByteLen(int ggmlType, long numel) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outByteLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeIo.SYNOP_IO_GGML_TENSOR_BYTE_LEN.invokeExact(
                    ggmlType, numel, outByteLen, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            boolean found = outFound.get(ValueLayout.JAVA_BOOLEAN, 0L);
            return SynopResult.ok(found
                    ? OptionalLong.of(outByteLen.get(ValueLayout.JAVA_LONG, 0L))
                    : OptionalLong.empty());
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GgufWriter> newGgufWriter() {
        return GgufWriter.create();
    }

    public static SynopResult<GgufFile> parseGguf(byte[] data) {
        return GgufFile.parse(data);
    }

    public static SynopResult<GgufFile> loadGguf(Path path) {
        return GgufFile.load(path);
    }

    // =========================================================================
    // 3. Zero-Copy OS MmapFile Factory (5 symbols in MmapFile)
    // =========================================================================

    public static SynopResult<MmapFile> openMmap(Path path) {
        return MmapFile.open(path);
    }

    // =========================================================================
    // 4. Parallel DataLoader & Samplers (2 symbols)
    // =========================================================================

    public static SynopResult<int[]> buildSampleIndices(
            long datasetLen,
            String sampler,
            long seed,
            long epoch,
            long worldSize,
            long rank,
            boolean shuffle,
            boolean dropLast) {
        if (datasetLen < 0L || worldSize < 0L || rank < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "negative dataset/distributed parameter");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment samplerSeg = sampler == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(sampler, StandardCharsets.UTF_8);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_BUILD_SAMPLE_INDICES.invokeExact(
                    datasetLen, samplerSeg, seed, epoch, worldSize, rank, shuffle, dropLast,
                    MemorySegment.NULL, 0L, outLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            if (len > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "sample index count overflow: " + len);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_INT, len);
            int status = (int) NativeIo.SYNOP_IO_BUILD_SAMPLE_INDICES.invokeExact(
                    datasetLen, samplerSeg, seed, epoch, worldSize, rank, shuffle, dropLast,
                    buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ParallelBatchIndices> parallelBatchIndices(
            long datasetLen,
            long batchSize,
            long numWorkers,
            boolean dropLast,
            String sampler,
            long seed,
            long epoch) {
        if (datasetLen < 0L || batchSize < 0L || numWorkers < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "negative dataloader parameter");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment samplerSeg = sampler == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(sampler, StandardCharsets.UTF_8);
            MemorySegment outFlatLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outNumBatches = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_PARALLEL_BATCH_INDICES.invokeExact(
                    datasetLen, batchSize, numWorkers, dropLast, samplerSeg, seed, epoch,
                    MemorySegment.NULL, 0L, outFlatLen,
                    MemorySegment.NULL, 0L, outNumBatches);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long flatLen = outFlatLen.get(ValueLayout.JAVA_LONG, 0L);
            long numBatches = outNumBatches.get(ValueLayout.JAVA_LONG, 0L);
            if (flatLen > Integer.MAX_VALUE || numBatches + 1L > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "batch index count overflow");
            }
            if (flatLen == 0L && numBatches == 0L) {
                return SynopResult.ok(new ParallelBatchIndices(new int[0], new int[] {0}, 0));
            }
            long offsetsCap = numBatches + 1L;
            MemorySegment flatBuf = arena.allocate(ValueLayout.JAVA_INT, Math.max(1L, flatLen));
            MemorySegment offsetsBuf = arena.allocate(ValueLayout.JAVA_INT, offsetsCap);
            int status = (int) NativeIo.SYNOP_IO_PARALLEL_BATCH_INDICES.invokeExact(
                    datasetLen, batchSize, numWorkers, dropLast, samplerSeg, seed, epoch,
                    flatBuf, flatLen, outFlatLen,
                    offsetsBuf, offsetsCap, outNumBatches);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int[] flat = flatLen == 0L
                    ? new int[0]
                    : flatBuf.asSlice(0L, flatLen * ValueLayout.JAVA_INT.byteSize())
                            .toArray(ValueLayout.JAVA_INT);
            int[] offsets = offsetsBuf.toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(new ParallelBatchIndices(flat, offsets, (int) numBatches));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 5. Full 29-Symbol Format Catalog (1 symbol)
    // =========================================================================

    public static SynopResult<IoFormatCatalog> formatCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeIo.IO_FORMAT_CATALOG_LAYOUT);
            int status = (int) NativeIo.SYNOP_IO_FORMAT_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IoFormatCatalog(
                    (int) NativeIo.VH_CAT_GGML_F32.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_F16.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_BF16.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_Q4_0.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_Q8_0.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_Q4_K.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_Q5_K.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_Q6_K.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGML_IQ2_XXS.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGUF_TENSOR_INFO_BYTES.get(out, 0L),
                    (int) NativeIo.VH_CAT_GGUF_META_VALUE_BYTES.get(out, 0L),
                    (int) NativeIo.VH_CAT_DATALOADER_CONFIG_BYTES.get(out, 0L),
                    (int) NativeIo.VH_CAT_SAMPLER_KIND_BYTES.get(out, 0L),
                    (int) NativeIo.VH_CAT_MMAP_FILE_BYTES.get(out, 0L),
                    (int) NativeIo.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal Array Marshaling Helpers
    // =========================================================================

    private static MemorySegment allocCStringArray(Arena arena, String[] strings) {
        if (strings == null) {
            return MemorySegment.NULL;
        }
        MemorySegment arr = arena.allocate(ValueLayout.ADDRESS, strings.length);
        for (int i = 0; i < strings.length; i++) {
            MemorySegment strSeg = strings[i] == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(strings[i], StandardCharsets.UTF_8);
            arr.setAtIndex(ValueLayout.ADDRESS, i, strSeg);
        }
        return arr;
    }

    private static MemorySegment allocTensorHandleArray(Arena arena, Tensor[] tensors) {
        if (tensors == null) {
            return MemorySegment.NULL;
        }
        MemorySegment arr = arena.allocate(ValueLayout.ADDRESS, tensors.length);
        for (int i = 0; i < tensors.length; i++) {
            MemorySegment h = tensors[i] == null ? MemorySegment.NULL : tensors[i].rawHandle();
            arr.setAtIndex(ValueLayout.ADDRESS, i, h);
        }
        return arr;
    }
}
