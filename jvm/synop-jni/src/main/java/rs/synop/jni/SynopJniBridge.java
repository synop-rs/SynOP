package rs.synop.jni;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Android ART (Java 17 bytecode) and Linux JVM JNI bridge forwarding directly to {@code libsynop_ffi}.
 */
public final class SynopJniBridge {
    public static final int SYNOP_OK = 0;
    public static final int SYNOP_ERR_NULL_POINTER = 1;
    public static final int SYNOP_ERR_INVALID_ARG = 2;
    public static final int SYNOP_ERR_NON_FINITE = 3;
    public static final int SYNOP_ERR_OUT_OF_DOMAIN = 4;
    public static final int SYNOP_ERR_COMPUTE = 5;
    public static final int SYNOP_ERR_RL = 6;
    public static final int SYNOP_ERR_PANIC = 255;

    public static final int OPD_MODE_REVERSE_KL = 0;
    public static final int OPD_MODE_FORWARD_KL = 1;
    public static final int OPD_MODE_JENSEN_SHANNON = 2;

    public static final int DTYPE_CODEC_CATALOG_LEN = 13;
    public static final int OPSCHEMA_SLOT_CATALOG_LEN = 9;
    public static final int HAL_CPU_ISA_SUMMARY_LEN = 4;
    public static final int HAL_ABI_CATALOG_LEN = 14;
    public static final int COMPUTE_KERNEL_CATALOG_LEN = 12;
    public static final int DIST_RUNTIME_CATALOG_LEN = 7;
    public static final int GRAPH_COMPILER_CATALOG_LEN = 7;
    public static final int TENSOR_BACKEND_CATALOG_LEN = 7;
    public static final int IO_FORMAT_CATALOG_LEN = 15;
    public static final int VISION_LAYER_CATALOG_LEN = 32;
    public static final int AUDIO_CATALOG_LEN = 18;
    public static final int THREE_D_CATALOG_LEN = 11;
    public static final int AUTOGRAD_RUNTIME_CATALOG_LEN = 6;
    public static final int NN_CATALOG_LEN = 16;
    public static final int INSPECT_RUNTIME_CATALOG_LEN = 6;
    public static final int MODEL_CATALOG_LEN = 11;
    public static final int SERVE_CATALOG_LEN = 12;
    public static final int FRAMEWORK_CATALOG_LEN = 8;
    public static final int RL_CATALOG_LEN = 8;

    static {
        loadNativeLibrary();
    }

    private SynopJniBridge() {}

    private static void loadNativeLibrary() {
        String jniDir = System.getenv("SYNOP_JNI_LIB_DIR");
        if (jniDir != null && !jniDir.isEmpty()) {
            File candidate = new File(jniDir, System.mapLibraryName("synop_jni"));
            if (candidate.isFile()) {
                System.load(candidate.getAbsolutePath());
                return;
            }
        }
        System.loadLibrary("synop_jni");
    }

    // -------------------------------------------------------------------------
    // Metadata & PanicFirewall
    // -------------------------------------------------------------------------

    public static native String versionUtf8();

    public static native int abiVersion();

    public static native int coreOpCount();

    public static native int lastErrorCode();

    public static native String lastErrorUtf8();

    public static native void clearLastError();

    // -------------------------------------------------------------------------
    // Safety Primitives
    // -------------------------------------------------------------------------

    public static native int validateFiniteF32(float value);

    public static native int validatePositiveF32(float value);

    public static native int validateUnitIntervalF32(float value);

    public static native int validateLogProbF32(float value);

    public static native boolean isValidDeviceAddr(long addr);

    public static native int numericStatusClear();

    public static native boolean numericStatusIsClean();

    // -------------------------------------------------------------------------
    // Zero-Copy DirectByteBuffer Tensor Ops
    // -------------------------------------------------------------------------

    public static native int tensorFromDirectF32Finite(
            ByteBuffer directBuf,
            int numel,
            long[] dims,
            long[] outHandle
    );

    public static native int tensorFromDirectF32MaskSafe(
            ByteBuffer directBuf,
            int numel,
            long[] dims,
            long[] outHandle
    );

    public static native int tensorCausalMaskF32(long seqLen, long[] outHandle);

    public static native int tensorApplyAdditiveMask(
            long scoresHandle,
            long maskHandle,
            long[] outHandle
    );

    public static native int tensorSoftmaxMaskSafe(long logitsHandle, long[] outHandle);

    public static native int tensorLogSoftmaxMaskSafe(long logitsHandle, long[] outHandle);

    public static native int tensorAddFinite(long aHandle, long bHandle, long[] outHandle);

    public static native int tensorMatmul(
            long aHandle,
            long bHandle,
            boolean transposeB,
            long[] outHandle
    );

    public static native int tensorCopyToDirectF32(long handle, ByteBuffer directBuf, int cap);

    public static native long tensorNumel(long handle);

    public static native void tensorFree(long handle);

    // -------------------------------------------------------------------------
    // Layer 6 RL
    // -------------------------------------------------------------------------

    public static native int rlGrpoLoss(
            float[] policy,
            float[] old,
            float[] ref,
            float[] adv,
            double clipLow,
            double clipHigh,
            double klBeta,
            double[] out5
    );

    public static native int rlOpdDivergenceLoss(
            float[] studentLogProbs,
            float[] teacherLogProbs,
            int mode,
            double[] outLoss
    );

    // -------------------------------------------------------------------------
    // Stage 1 Foundation & Layer 0 HAL Introspection
    // -------------------------------------------------------------------------

    public static native int dtypeCount();

    public static native int quantSchemeCount();

    public static native int dtypeCodecCatalogCounts(int[] out);

    public static native int opSchemaSlotCatalogCounts(int[] out);

    public static native int halCpuIsaSummary(int[] out);

    public static native int halGpuArchSmVersion(int smCode);

    public static native int halAbiCatalogCounts(int[] out);

    // -------------------------------------------------------------------------
    // Stage 2 Mobile-Critical Layer 1-2 Compute, Dist, Graph, Linalg & I/O
    // -------------------------------------------------------------------------

    public static native int computeRmsNorm(
            long xHandle,
            long weightHandle,
            float eps,
            long[] outHandle
    );

    public static native int computeSilu(long xHandle, long[] outHandle);

    public static native int computeGelu(long xHandle, long[] outHandle);

    public static native String computeFlashAttnResolveVersion(
            int smMajor,
            int smMinor,
            String requested
    );

    public static native int computeKernelCatalogCounts(int[] out);

    public static native int distCatalogCounts(int[] out);

    public static native int graphCatalogCounts(int[] out);

    public static native int tensorCatalogCounts(int[] out);

    public static native int ioCatalogCounts(int[] out);

    public static native int linalgCholesky(long aHandle, long[] outHandle);

    public static native int linalgSolve(long aHandle, long bHandle, long[] outHandle);

    public static native int linalgSlogdet(long aHandle, double[] outSignLogabsdet);

    public static native byte[] ioSafetensorsSerializeSingle(String name, long tensorHandle);

    public static native int ioSafetensorsDeserializeSingle(
            byte[] bytes,
            String name,
            long[] outHandle
    );

    public static native int ioSafetensorsVerifyRoundtrip(byte[] bytes);

    // -------------------------------------------------------------------------
    // Stage 3 Mobile Media/Audio/3DGS & Layer 3 Catalogs
    // -------------------------------------------------------------------------

    public static native int visionArgb8888ToNchwF32(
            int[] argbPixels,
            int width,
            int height,
            long[] outHandle
    );

    /**
     * Runs 2D NMS via {@code synop_vision_nms_2d}.
     *
     * @return number of kept box indices ({@code >= 0}) on success, or {@code -SynopStatus} on error.
     */
    public static native int visionBoxNms(
            float[] boxesXyxy,
            float[] scores,
            float iouThreshold,
            int[] outIndices
    );

    public static native int visionCatalogCounts(int[] out);

    public static native int audioPcm16ToMonoTensorF32(
            short[] pcmSamples,
            int channels,
            long[] outHandle
    );

    public static native int audioLogMelSpectrogram(
            long waveformHandle,
            int sampleRate,
            int nFft,
            int hopLength,
            int nMels,
            long[] outHandle
    );

    public static native int audioCatalogCounts(int[] out);

    public static native int threeDCameraRender3dgs(
            float[] means,
            float[] scales,
            float[] quats,
            float[] opacities,
            float[] colors,
            float[] intrinsics9AndPose7,
            int width,
            int height,
            long[] outHandle
    );

    public static native int threeDCatalogCounts(int[] out);

    public static native int autogradCatalogCounts(int[] out);

    public static native int nnCatalogCounts(int[] out);

    public static native int inspectCatalogCounts(int[] out);

    // -------------------------------------------------------------------------
    // Stage 4 Mobile-Critical Layer 4-6 Model, Serving, Framework & RL
    // -------------------------------------------------------------------------

    public static native int modelArchitectureFamilyCount();

    public static native int modelCatalogCounts(int[] out);

    /**
     * Samples the argmax token greedily via {@code synop_serve_token_sampler_*}.
     *
     * @return sampled token id ({@code >= 0}) on success, or {@code -SynopStatus} on error.
     */
    public static native int serveSampleGreedyToken(float[] logits);

    public static native int serveCatalogCounts(int[] out);

    public static native int frameworkCatalogCounts(int[] out);

    public static native int rlCatalogCounts(int[] out);

    public static native int rlGrpoAdvantages(
            long[] groupIds,
            float[] rewards,
            boolean scaleByStd,
            double eps,
            float[] outAdv
    );

    public static native long rlUniformReplayCreate(long capacity);

    public static native int rlUniformReplayPush(
            long handle,
            float[] obs,
            float[] action,
            float reward,
            float[] nextObs,
            boolean terminated,
            boolean truncated
    );

    public static native long rlUniformReplayLen(long handle);

    public static native void rlUniformReplayFree(long handle);

    public static native int rlSyncVecEnvCreate(
            int numEnvs,
            int obsDim,
            int actionDim,
            SynopEnvCallback callback,
            long[] outHandle
    );

    public static native int rlSyncVecEnvResetAll(
            long handle,
            boolean hasSeed,
            long seed,
            float[] outObsFlat
    );

    public static native int rlSyncVecEnvStepAll(
            long handle,
            float[] actionsFlat,
            float[] outObsFlat,
            float[] outRewards,
            byte[] outTerminated,
            byte[] outTruncated
    );

    public static native void rlSyncVecEnvFree(long handle);

    // -------------------------------------------------------------------------
    // Ergonomic DirectByteBuffer Helpers (Android ART & JVM native-order safe)
    // -------------------------------------------------------------------------

    public static ByteBuffer allocateDirectFloatBuffer(int numFloats) {
        if (numFloats < 0) {
            throw new IllegalArgumentException("numFloats must be non-negative: " + numFloats);
        }
        return ByteBuffer.allocateDirect(Math.multiplyExact(numFloats, Float.BYTES))
                .order(ByteOrder.nativeOrder());
    }

    public static ByteBuffer allocateDirectFloatBuffer(float[] values) {
        if (values == null) {
            throw new IllegalArgumentException("values must not be null");
        }
        ByteBuffer buffer = allocateDirectFloatBuffer(values.length);
        buffer.asFloatBuffer().put(values);
        return buffer;
    }

    public static float[] readDirectFloatBuffer(ByteBuffer directBuf, int count) {
        if (directBuf == null) {
            throw new IllegalArgumentException("directBuf must not be null");
        }
        if (!directBuf.isDirect()) {
            throw new IllegalArgumentException("directBuf must be a direct ByteBuffer");
        }
        if (count < 0) {
            throw new IllegalArgumentException("count must be non-negative: " + count);
        }
        int requiredBytes = Math.multiplyExact(count, Float.BYTES);
        if (directBuf.capacity() < requiredBytes) {
            throw new IllegalArgumentException(
                    "directBuf capacity " + directBuf.capacity() + " < required bytes " + requiredBytes
            );
        }
        ByteBuffer view = directBuf.duplicate().order(ByteOrder.nativeOrder());
        view.position(0);
        float[] out = new float[count];
        view.asFloatBuffer().get(out);
        return out;
    }
}
