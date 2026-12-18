package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Stateless learning-rate scheduler functions (8 of 9 schedulers; see {@link ReduceLrOnPlateau}
 * for the stateful 9th scheduler).
 */
public final class LrSchedulers {
    private LrSchedulers() {}

    public static SynopResult<Float> cosineWarmupLr(
            float baseLr, float minLr, long warmupSteps, long totalSteps, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_COSINE_WARMUP_LR.invokeExact(
                    baseLr, minLr, warmupSteps, totalSteps, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> stepLr(float baseLr, long stepSize, float gamma, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STEP_LR.invokeExact(
                    baseLr, stepSize, gamma, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> multiStepLr(
            float baseLr, long[] milestones, float gamma, long step) {
        try (Arena arena = Arena.ofConfined()) {
            long count = milestones == null ? 0L : milestones.length;
            MemorySegment msSeg = count == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, milestones);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_MULTI_STEP_LR.invokeExact(
                    baseLr, msSeg, count, gamma, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> exponentialLr(float baseLr, float gamma, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_EXPONENTIAL_LR.invokeExact(
                    baseLr, gamma, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> linearLr(
            float baseLr, float startFactor, float endFactor, long totalIters, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_LINEAR_LR.invokeExact(
                    baseLr, startFactor, endFactor, totalIters, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> polynomialLr(
            float baseLr, float endLr, long totalIters, float power, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_POLYNOMIAL_LR.invokeExact(
                    baseLr, endLr, totalIters, power, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> oneCycleLr(
            float maxLr,
            long totalSteps,
            float pctStart,
            float divFactor,
            float finalDivFactor,
            long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ONE_CYCLE_LR.invokeExact(
                    maxLr, totalSteps, pctStart, divFactor, finalDivFactor, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> cosineWarmRestartsLr(
            float baseLr, long t0, long tMult, float etaMin, long step) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_COSINE_WARM_RESTARTS_LR.invokeExact(
                    baseLr, t0, tMult, etaMin, step, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
