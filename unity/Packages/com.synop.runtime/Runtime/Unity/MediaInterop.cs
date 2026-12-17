#if UNITY_5_3_OR_NEWER
using System;
using Unity.Collections;
using UnityEngine;
using SynOP.Core;
using SynOP.Safety;

namespace SynOP.Unity
{
    /// <summary>
    /// Zero-GC Unity `Texture2D` (RGB/RGBA -> NCHW `[1, 3, H, W]`) and `AudioClip` (PCM -> `[samples]`) bridges.
    /// Compiled only inside Unity Editor / Player (`UNITY_5_3_OR_NEWER`).
    /// </summary>
    public static class MediaInterop
    {
        /// <summary>
        /// Converts a readable RGBA32/Color32 `Texture2D` into a proven-finite NCHW `[1, 3, height, width]` tensor
        /// normalized to `[0, 1]`. Uses caller-supplied `scratchBuffer` (`3 * width * height`) for 0B GC allocation.
        /// </summary>
        public static SynopResult<Tensor> Texture2DToNchwF32(
            Texture2D texture,
            Span<float> scratchBuffer,
            bool flipVertical = true)
        {
            if (texture == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "texture is null");
            }

            int width = texture.width;
            int height = texture.height;
            if (width <= 0 || height <= 0)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "texture dimensions must be > 0");
            }

            long planeLong = (long)width * height;
            long neededLong = planeLong * 3L;
            if (neededLong > int.MaxValue)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "texture exceeds 32-bit buffer capacity");
            }

            int plane = (int)planeLong;
            int needed = (int)neededLong;
            if (scratchBuffer.Length < needed)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "scratchBuffer smaller than 3 * width * height");
            }

            NativeArray<Color32> raw = texture.GetRawTextureData<Color32>();
            if (!raw.IsCreated || raw.Length < plane)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "texture raw Color32 buffer smaller than width * height");
            }

            const float inv255 = 1.0f / 255.0f;

            for (int y = 0; y < height; y++)
            {
                int srcRow = flipVertical ? (height - 1 - y) * width : y * width;
                int dstRow = y * width;
                for (int x = 0; x < width; x++)
                {
                    Color32 px = raw[srcRow + x];
                    int idx = dstRow + x;
                    scratchBuffer[idx] = px.r * inv255;
                    scratchBuffer[plane + idx] = px.g * inv255;
                    scratchBuffer[(plane * 2) + idx] = px.b * inv255;
                }
            }

            ReadOnlySpan<long> dims = stackalloc long[] { 1L, 3L, height, width };
            return Tensor.FromF32Finite(scratchBuffer.Slice(0, needed), dims);
        }

        /// <summary>
        /// Copies mono-downmixed PCM samples from a Unity `AudioClip` into a proven-finite 1D `[numSamples]` tensor
        /// using caller-supplied `scratchBuffer` (`clip.samples * clip.channels`).
        /// </summary>
        public static SynopResult<Tensor> AudioClipToMonoTensorF32(
            AudioClip clip,
            float[] scratchBuffer,
            int offsetSamples = 0)
        {
            if (clip == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "clip is null");
            }

            int samples = clip.samples;
            int channels = clip.channels;
            if (samples <= 0 || channels <= 0)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "clip samples and channels must be > 0");
            }

            long totalLong = (long)samples * channels;
            if (totalLong > int.MaxValue)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "clip exceeds 32-bit buffer capacity");
            }

            int total = (int)totalLong;
            if (scratchBuffer == null || scratchBuffer.Length < total)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "scratchBuffer smaller than samples * channels");
            }

            if (!clip.GetData(scratchBuffer, offsetSamples))
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "AudioClip.GetData failed");
            }

            if (channels > 1)
            {
                float invCh = 1.0f / channels;
                for (int i = 0; i < samples; i++)
                {
                    float sum = 0f;
                    int baseIdx = i * channels;
                    for (int c = 0; c < channels; c++)
                    {
                        sum += scratchBuffer[baseIdx + c];
                    }
                    scratchBuffer[i] = sum * invCh;
                }
            }

            ReadOnlySpan<long> dims = stackalloc long[] { samples };
            return Tensor.FromF32Finite(new ReadOnlySpan<float>(scratchBuffer, 0, samples), dims);
        }
    }
}
#endif
