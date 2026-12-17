#if UNITY_5_3_OR_NEWER
using System;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using SynOP.Core;
using SynOP.Safety;

namespace SynOP.Unity
{
    /// <summary>
    /// Zero-GC Unity `NativeArray&lt;float&gt;` interop helpers over `SynOP.Core.Tensor`.
    /// Compiled only inside Unity Editor / Player (`UNITY_5_3_OR_NEWER`).
    /// </summary>
    public static class SynopUnityExtensions
    {
        public static unsafe SynopResult<Tensor> FromNativeArrayFinite(
            NativeArray<float> data,
            ReadOnlySpan<long> dims)
        {
            if (!data.IsCreated)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "NativeArray is not created");
            }

            void* ptr = NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(data);
            ReadOnlySpan<float> span = new ReadOnlySpan<float>(ptr, data.Length);
            return Tensor.FromF32Finite(span, dims);
        }

        public static unsafe SynopUnitResult CopyF32ToNativeArray(
            this Tensor tensor,
            NativeArray<float> destination)
        {
            if (tensor == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "tensor is null"));
            }

            if (!destination.IsCreated)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "destination NativeArray is not created"));
            }

            void* ptr = NativeArrayUnsafeUtility.GetUnsafePtr(destination);
            Span<float> span = new Span<float>(ptr, destination.Length);
            return tensor.CopyF32To(span);
        }
    }
}
#endif
