package rs.synop.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeAudio;

/**
 * STFT configuration matching C99 {@code SynopAudioStftConfig} (20 bytes).
 */
public record StftConfig(
        int nFft,
        int hopLength,
        int windowKind,
        int padMode,
        boolean center,
        boolean normalized
) {
    public static StftConfig defaultHann(int nFft, int hopLength) {
        return new StftConfig(
                nFft,
                hopLength,
                NativeAudio.SYNOP_AUDIO_WINDOW_HANN,
                NativeAudio.SYNOP_AUDIO_STFT_PAD_REFLECT,
                true,
                false);
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeAudio.AUDIO_STFT_CONFIG_LAYOUT);
        NativeAudio.VH_STFT_N_FFT.set(seg, 0L, nFft);
        NativeAudio.VH_STFT_HOP_LENGTH.set(seg, 0L, hopLength);
        NativeAudio.VH_STFT_WINDOW_KIND.set(seg, 0L, windowKind);
        NativeAudio.VH_STFT_PAD_MODE.set(seg, 0L, padMode);
        NativeAudio.VH_STFT_CENTER.set(seg, 0L, (byte) (center ? 1 : 0));
        NativeAudio.VH_STFT_NORMALIZED.set(seg, 0L, (byte) (normalized ? 1 : 0));
        return seg;
    }
}
