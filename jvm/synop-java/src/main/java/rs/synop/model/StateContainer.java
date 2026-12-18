package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Pure functional CoW runtime state container handle ({@code SynopModelStateContainerHandle}).
 */
public final class StateContainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    StateContainer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<StateStampInfo> stamp() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.STATE_STAMP_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_STAMP
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(StateStampInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> advanceEpoch(long expectedEpoch) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_ADVANCE_EPOCH
                    .invokeExact(rawHandle(), expectedEpoch, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertSpiking(String role, int slotId, Tensor membranePotential) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_SPIKING.invokeExact(
                    rawHandle(), roleSeg, slotId, ModelTensorBridge.unwrap(membranePotential));
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertWorldLatent(
            String role, int slotId, Tensor latentZ, long worldStep) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_WORLD_LATENT.invokeExact(
                    rawHandle(), roleSeg, slotId, ModelTensorBridge.unwrap(latentZ), worldStep);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertControlWindow(
            String role,
            int slotId,
            Tensor obsWindow,
            Tensor actionChunk,
            int controlHz,
            long tick) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_CONTROL_WINDOW
                    .invokeExact(
                            rawHandle(),
                            roleSeg,
                            slotId,
                            ModelTensorBridge.unwrap(obsWindow),
                            ModelTensorBridge.unwrap(actionChunk),
                            controlHz,
                            tick);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertDenoisingTrajectory(
            String role, int slotId, Tensor noisyLatent, int totalSteps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_DENOISING_TRAJECTORY
                    .invokeExact(
                            rawHandle(),
                            roleSeg,
                            slotId,
                            ModelTensorBridge.unwrap(noisyLatent),
                            totalSteps);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> insertDiscreteDiffusion(
            String role,
            int slotId,
            int[] promptTokens,
            long genLen,
            int maskTokenId,
            int totalSteps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int[] safePrompt = promptTokens == null ? new int[0] : promptTokens;
            MemorySegment promptSeg = ModelTensorBridge.allocInts(arena, safePrompt);
            MemorySegment outRemaining = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_DISCRETE_DIFFUSION
                    .invokeExact(
                            rawHandle(),
                            roleSeg,
                            slotId,
                            promptSeg,
                            (long) safePrompt.length,
                            genLen,
                            maskTokenId,
                            totalSteps,
                            outRemaining);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outRemaining.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertCalibrationStats(String role, int slotId, Tensor amaxTensor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_INSERT_CALIBRATION_STATS
                    .invokeExact(
                            rawHandle(), roleSeg, slotId, ModelTensorBridge.unwrap(amaxTensor));
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StateContainer> forkBranch(boolean deep) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_STATE_CONTAINER_FORK_BRANCH
                    .invokeExact(rawHandle(), deep, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StateContainer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_STATE_CONTAINER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
