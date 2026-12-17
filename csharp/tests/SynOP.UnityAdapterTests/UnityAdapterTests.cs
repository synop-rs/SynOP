using System;
using SynOP.Core;
using SynOP.Rl;
using SynOP.Safety;
using SynOP.ThreeD;
using SynOP.Unity;
using Unity.Collections;
using UnityEngine;
using Xunit;

namespace SynOP.UnityAdapterTests
{
    public sealed class UnityAdapterTests
    {
        // ====================================================================
        // 1. SynopUnityExtensions (NativeArray<float> <-> live Rust Tensor)
        // ====================================================================

        [Fact]
        public void NativeArrayFiniteRoundTripAndNanRejection()
        {
            using NativeArray<float> src = new NativeArray<float>(
                new float[] { 1.5f, -2.25f, 3.75f, 4.0f },
                Allocator.Temp);
            ReadOnlySpan<long> dims = stackalloc long[] { 2L, 2L };

            using Tensor tensor = SynopUnityExtensions.FromNativeArrayFinite(src, dims).Unwrap();
            Assert.True(tensor.IsValid);
            Assert.Equal(new long[] { 2L, 2L }, tensor.Shape().Unwrap());

            // Run a live native op (tensor + tensor) and copy directly back into a NativeArray<float>.
            using Tensor doubled = tensor.AddFinite(tensor).Unwrap();
            using NativeArray<float> dst = new NativeArray<float>(4, Allocator.Temp);
            doubled.CopyF32ToNativeArray(dst).Unwrap();

            Assert.Equal(3.0f, dst[0], 5);
            Assert.Equal(-4.5f, dst[1], 5);
            Assert.Equal(7.5f, dst[2], 5);
            Assert.Equal(8.0f, dst[3], 5);

            // Non-finite inputs (NaN / Inf) must be rejected by Rust's finite boundary check.
            using NativeArray<float> withNan = new NativeArray<float>(
                new float[] { 1.0f, float.NaN, 2.0f, 3.0f },
                Allocator.Temp);
            SynopResult<Tensor> nanRes = SynopUnityExtensions.FromNativeArrayFinite(withNan, dims);
            Assert.True(nanRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, nanRes.Error.Code);
            SynopException ex = Assert.Throws<SynopException>(() => nanRes.Unwrap());
            Assert.Equal(SynopStatus.ErrNonFinite, ex.StatusCode);

            using NativeArray<float> withInf = new NativeArray<float>(
                new float[] { 1.0f, float.PositiveInfinity, 2.0f, 3.0f },
                Allocator.Temp);
            SynopResult<Tensor> infRes = SynopUnityExtensions.FromNativeArrayFinite(withInf, dims);
            Assert.True(infRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, infRes.Error.Code);

            // Uncreated NativeArray / null Tensor guards return clean ErrNullPointer instead of crashing.
            NativeArray<float> uncreated = default;
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopUnityExtensions.FromNativeArrayFinite(uncreated, dims).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                tensor.CopyF32ToNativeArray(uncreated).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopUnityExtensions.CopyF32ToNativeArray(null!, dst).Error.Code);
        }

        // ====================================================================
        // 2. MediaInterop (Texture2D -> NCHW Tensor, AudioClip -> Mono Tensor)
        // ====================================================================

        [Fact]
        public void Texture2DToNchwF32ConvertsRgbLayoutAndVerticalFlip()
        {
            // Unity Texture2D raw layout is bottom-to-top rows (row 0 = bottom, row 1 = top).
            using Texture2D tex = new Texture2D(2, 2);
            tex.SetPixels32(new Color32[]
            {
                // Bottom row (y=0 in Unity)
                new Color32(255, 0,   0,   128), // (x=0, bottom-left)  -> pure red
                new Color32(0,   255, 0,   64),  // (x=1, bottom-right) -> pure green
                // Top row (y=1 in Unity)
                new Color32(0,   0,   255, 255), // (x=0, top-left)     -> pure blue
                new Color32(51,  102, 204, 17),  // (x=1, top-right)    -> (0.2, 0.4, 0.8)
            });

            float[] scratch = new float[3 * 2 * 2];

            // Default flipVertical = true puts Unity's top row first (NCHW row 0).
            using Tensor flipped = MediaInterop.Texture2DToNchwF32(tex, scratch, flipVertical: true).Unwrap();
            Assert.Equal(new long[] { 1L, 3L, 2L, 2L }, flipped.Shape().Unwrap());
            float[] data = flipped.ToF32Array().Unwrap();
            Assert.Equal(12, data.Length);

            // Plane 0 (R): [top-left=0, top-right=0.2, bottom-left=1.0, bottom-right=0]
            Assert.Equal(0.0f, data[0], 5);
            Assert.Equal(0.2f, data[1], 4);
            Assert.Equal(1.0f, data[2], 5);
            Assert.Equal(0.0f, data[3], 5);

            // Plane 1 (G): [top-left=0, top-right=0.4, bottom-left=0, bottom-right=1.0]
            Assert.Equal(0.0f, data[4], 5);
            Assert.Equal(0.4f, data[5], 4);
            Assert.Equal(0.0f, data[6], 5);
            Assert.Equal(1.0f, data[7], 5);

            // Plane 2 (B): [top-left=1.0, top-right=0.8, bottom-left=0, bottom-right=0]
            Assert.Equal(1.0f, data[8], 5);
            Assert.Equal(0.8f, data[9], 4);
            Assert.Equal(0.0f, data[10], 5);
            Assert.Equal(0.0f, data[11], 5);

            // flipVertical = false preserves raw row order (bottom row first).
            using Tensor unflipped = MediaInterop.Texture2DToNchwF32(tex, scratch, flipVertical: false).Unwrap();
            float[] rawData = unflipped.ToF32Array().Unwrap();
            Assert.Equal(1.0f, rawData[0], 5); // bottom-left R
            Assert.Equal(0.0f, rawData[2], 5); // top-left R
            Assert.Equal(1.0f, rawData[10], 5); // top-left B

            // Validation guards
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                MediaInterop.Texture2DToNchwF32(null!, scratch).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                MediaInterop.Texture2DToNchwF32(tex, new float[11]).Error.Code);
        }

        [Fact]
        public void AudioClipToMonoTensorF32DownmixesMultiChannelPcm()
        {
            // Stereo clip: 4 samples x 2 channels
            AudioClip stereo = AudioClip.Create("stereo_test", 4, 2, 16000, false);
            Assert.True(stereo.SetData(
                new float[]
                {
                    0.2f, 0.6f,   // mean = 0.4
                    -1.0f, 1.0f,  // mean = 0.0
                    0.5f, 0.5f,   // mean = 0.5
                    -0.4f, -0.8f, // mean = -0.6
                },
                offsetSamples: 0));

            float[] scratch = new float[4 * 2];
            using Tensor mono = MediaInterop.AudioClipToMonoTensorF32(stereo, scratch).Unwrap();
            Assert.Equal(new long[] { 4L }, mono.Shape().Unwrap());
            float[] pcm = mono.ToF32Array().Unwrap();
            Assert.Equal(0.4f, pcm[0], 5);
            Assert.Equal(0.0f, pcm[1], 5);
            Assert.Equal(0.5f, pcm[2], 5);
            Assert.Equal(-0.6f, pcm[3], 5);

            // 4-channel clip: 2 samples x 4 channels
            AudioClip quad = AudioClip.Create("quad_test", 2, 4, 48000, false);
            Assert.True(quad.SetData(
                new float[]
                {
                    0.1f, 0.2f, 0.3f, 0.4f,   // mean = 0.25
                    -0.2f, 0.4f, 0.6f, 0.8f,  // mean = 0.40
                },
                offsetSamples: 0));
            using Tensor quadMono = MediaInterop.AudioClipToMonoTensorF32(quad, new float[8]).Unwrap();
            float[] quadPcm = quadMono.ToF32Array().Unwrap();
            Assert.Equal(0.25f, quadPcm[0], 5);
            Assert.Equal(0.40f, quadPcm[1], 5);

            // Non-finite PCM sample is rejected by Rust finite tensor boundary.
            AudioClip badClip = AudioClip.Create("nan_test", 2, 1, 16000, false);
            Assert.True(badClip.SetData(new float[] { 0.1f, float.NaN }, 0));
            SynopResult<Tensor> badRes = MediaInterop.AudioClipToMonoTensorF32(badClip, new float[2]);
            Assert.True(badRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, badRes.Error.Code);

            // Guard checks
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                MediaInterop.AudioClipToMonoTensorF32(null!, scratch).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                MediaInterop.AudioClipToMonoTensorF32(stereo, new float[7]).Error.Code);
        }

        // ====================================================================
        // 3. SpatialInterop (Camera LH->RH + 3DGS Render, Transform WritePose7)
        // ====================================================================

        [Fact]
        public void FromUnityCameraConvertsIntrinsicsExtrinsicsAndRenders3Dgs()
        {
            // Case A: Default Unity camera at origin looking along +Z (OpenGL w2c = diag(1, 1, -1, 1)).
            Camera identityCam = new Camera
            {
                fieldOfView = 90.0f, // tan(45 deg) == 1.0 => fy == 0.5 * height
            };

            CameraIntrinsics cam = SpatialInterop.FromUnityCamera(identityCam, 16u, 12u).Unwrap();
            Assert.Equal(16u, cam.Width);
            Assert.Equal(12u, cam.Height);
            Assert.Equal(6.0f, cam.Fy, 4);
            Assert.Equal(6.0f, cam.Fx, 4);
            Assert.Equal(8.0f, cam.Cx, 5);
            Assert.Equal(6.0f, cam.Cy, 5);

            // diag(1, -1, -1) * diag(1, 1, -1) == diag(1, -1, +1) -> +Z forward!
            Assert.Equal(1.0f, cam.R00, 5);
            Assert.Equal(-1.0f, cam.R11, 5);
            Assert.Equal(1.0f, cam.R22, 5);
            Assert.Equal(0.0f, cam.Tx, 5);
            Assert.Equal(0.0f, cam.Ty, 5);
            Assert.Equal(0.0f, cam.Tz, 5);

            // Case B: Camera with 90 deg yaw + translation in OpenGL view coordinates (det(R_gl) = +1).
            Camera posedCam = new Camera
            {
                fieldOfView = 60.0f,
                worldToCameraMatrix = new Matrix4x4
                {
                    m00 = 0f,  m01 = 0f, m02 = 1f,  m03 = 1.5f,
                    m10 = 0f,  m11 = 1f, m12 = 0f,  m13 = -2.0f,
                    m20 = -1f, m21 = 0f, m22 = 0f,  m23 = -5.0f,
                    m30 = 0f,  m31 = 0f, m32 = 0f,  m33 = 1f,
                },
            };

            CameraIntrinsics posed = SpatialInterop.FromUnityCamera(posedCam, 8u, 8u).Unwrap();
            float expectedFy = 0.5f * 8u / Mathf.Tan(30.0f * Mathf.Deg2Rad);
            Assert.Equal(expectedFy, posed.Fy, 4);
            Assert.Equal(expectedFy, posed.Fx, 4);

            // Verify rows 1 and 2 negated, row 0 unchanged, and det(R) == +1 (proper RH rotation).
            Assert.Equal(0f, posed.R00, 5);  Assert.Equal(0f, posed.R01, 5);  Assert.Equal(1f, posed.R02, 5);
            Assert.Equal(0f, posed.R10, 5);  Assert.Equal(-1f, posed.R11, 5); Assert.Equal(0f, posed.R12, 5);
            Assert.Equal(1f, posed.R20, 5);  Assert.Equal(0f, posed.R21, 5);  Assert.Equal(0f, posed.R22, 5);
            Assert.Equal(1.5f, posed.Tx, 5);
            Assert.Equal(2.0f, posed.Ty, 5);
            Assert.Equal(5.0f, posed.Tz, 5);

            float det =
                posed.R00 * (posed.R11 * posed.R22 - posed.R12 * posed.R21) -
                posed.R01 * (posed.R10 * posed.R22 - posed.R12 * posed.R20) +
                posed.R02 * (posed.R10 * posed.R21 - posed.R11 * posed.R20);
            Assert.Equal(1.0f, det, 5);

            // Feed the converted Unity camera directly into live Rust 3DGS rendering!
            using GaussianSplat3dScene scene = GaussianSplat3dScene.Create(12u, 42UL).Unwrap();
            using GaussianSplatRenderResult render = scene.RenderCamera(posed).Unwrap();
            Assert.Equal((nuint)(8 * 8 * 3), render.Image.Numel().Unwrap());
            render.Image.AssertFinite().Unwrap();

            // Error guards
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SpatialInterop.FromUnityCamera(null!, 8u, 8u).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SpatialInterop.FromUnityCamera(identityCam, 0u, 8u).Error.Code);
            Camera badFovCam = new Camera { fieldOfView = 180.0f };
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SpatialInterop.FromUnityCamera(badFovCam, 8u, 8u).Error.Code);
        }

        [Fact]
        public void WritePose7RoundTripsThroughLiveRustTensor()
        {
            Transform tr = new Transform
            {
                position = new Vector3(1.25f, -3.5f, 7.75f),
                rotation = new Quaternion(0.0f, 0.70710677f, 0.0f, 0.70710677f),
            };

            Span<float> poseBuf = stackalloc float[7];
            SpatialInterop.WritePose7(tr, poseBuf);

            // Round-trip through live Rust finite Tensor -> Span copy.
            ReadOnlySpan<long> dims = stackalloc long[] { 7L };
            using Tensor poseTensor = Tensor.FromF32Finite(poseBuf, dims).Unwrap();
            Span<float> readBack = stackalloc float[7];
            poseTensor.CopyF32To(readBack).Unwrap();

            Assert.Equal(1.25f, readBack[0], 5);
            Assert.Equal(-3.5f, readBack[1], 5);
            Assert.Equal(7.75f, readBack[2], 5);
            Assert.Equal(0.0f, readBack[3], 5);
            Assert.Equal(0.70710677f, readBack[4], 5);
            Assert.Equal(0.0f, readBack[5], 5);
            Assert.Equal(0.70710677f, readBack[6], 5);

            // Validation guards
            Assert.Throws<ArgumentNullException>(() => SpatialInterop.WritePose7(null!, new float[7]));
            Assert.Throws<ArgumentException>(() => SpatialInterop.WritePose7(tr, new float[6]));
        }

        // ====================================================================
        // 4. SynopVecEnvBehaviour (Concrete Subclass -> Live Rust SyncVecEnv)
        // ====================================================================

        private sealed class TestCartEnv : SynopVecEnvBehaviour
        {
            private readonly float[] _pos;
            private readonly float[] _vel;
            private readonly int[] _steps;

            public int ResetCalls { get; private set; }
            public int StepCalls { get; private set; }
            public ulong?[] ReceivedSeeds { get; }

            public TestCartEnv(int numEnvs, int obsDim, int actionDim)
            {
                ConfigureDimensions(numEnvs, obsDim, actionDim);
                int n = Math.Max(1, numEnvs);
                _pos = new float[n];
                _vel = new float[n];
                _steps = new int[n];
                ReceivedSeeds = new ulong?[n];
            }

            protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut)
            {
                ResetCalls++;
                ReceivedSeeds[envIndex] = seed;
                float seedOffset = seed.HasValue ? (float)(seed.Value % 10UL) * 0.01f : 0.0f;
                _pos[envIndex] = envIndex * 0.1f + seedOffset;
                _vel[envIndex] = 0.0f;
                _steps[envIndex] = 0;

                obsOut[0] = _pos[envIndex];
                obsOut[1] = _vel[envIndex];
                obsOut[2] = (float)envIndex;
                obsOut[3] = 0.0f;
                return SynopUnitResult.Ok();
            }

            protected override SynopResult<EnvStepOutput> OnStepEnv(
                int envIndex,
                ReadOnlySpan<float> action,
                Span<float> nextObsOut)
            {
                StepCalls++;
                float force = action[0];
                _vel[envIndex] += force * 0.5f;
                _pos[envIndex] += _vel[envIndex];
                _steps[envIndex]++;

                bool terminated = Math.Abs(_pos[envIndex]) >= 2.0f;
                bool truncated = !terminated && _steps[envIndex] >= 3;
                float reward = terminated ? -1.0f : (1.0f - 0.1f * Math.Abs(_pos[envIndex]));

                nextObsOut[0] = _pos[envIndex];
                nextObsOut[1] = _vel[envIndex];
                nextObsOut[2] = (float)envIndex;
                nextObsOut[3] = (float)_steps[envIndex];

                return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward, terminated, truncated));
            }
        }

        [Fact]
        public void SynopVecEnvBehaviourRunsLiveSyncVecEnvResetStepAndDeterministicDispose()
        {
            using TestCartEnv env = new TestCartEnv(numEnvs: 3, obsDim: 4, actionDim: 1);
            Assert.False(env.IsInitialized);
            Assert.Equal(3, env.NumEnvs);
            Assert.Equal(4, env.ObsDim);
            Assert.Equal(1, env.ActionDim);

            // Calling ResetAll / StepAll before InitializeVecEnv fails cleanly.
            Assert.Equal(SynopStatus.ErrInvalidArg, env.ResetAll().Error.Code);
            Assert.Equal(SynopStatus.ErrInvalidArg, env.StepAll(new float[] { 0f, 0f, 0f }).Error.Code);

            // Initialize live Rust SyncVecEnv via IL2CPP AOT static trampolines + GCHandle.
            env.InitializeVecEnv().Unwrap();
            Assert.True(env.IsInitialized);

            float[] initialObs = env.ResetAll(seed: 42UL).Unwrap();
            Assert.Equal(3 * 4, initialObs.Length);
            Assert.Equal(3, env.ResetCalls);
            // Rust SyncVecEnv offsets per-env seeds deterministically (baseSeed + envIndex).
            Assert.Equal(42UL, env.ReceivedSeeds[0]);
            Assert.Equal(43UL, env.ReceivedSeeds[1]);
            Assert.Equal(44UL, env.ReceivedSeeds[2]);
            for (int i = 0; i < initialObs.Length; i++)
            {
                Assert.True(!float.IsNaN(initialObs[i]) && !float.IsInfinity(initialObs[i]));
            }
            Assert.Equal(0.02f, initialObs[0], 4);  // env 0: 0.0 + (42 % 10) * 0.01
            Assert.Equal(0.13f, initialObs[4], 4);  // env 1: 0.1 + (43 % 10) * 0.01
            Assert.Equal(0.24f, initialObs[8], 4);  // env 2: 0.2 + (44 % 10) * 0.01

            // Step 1: env 0 small force (alive), env 1 large force (terminates immediately: pos >= 2.0), env 2 zero force (alive).
            VecEnvStepResult step1 = env.StepAll(new float[] { 0.5f, 5.0f, 0.0f }).Unwrap();
            Assert.Equal(3, env.StepCalls);
            Assert.Equal(3 * 4, step1.ObsFlat.Length);
            Assert.Equal(3, step1.Steps.Length);
            for (int i = 0; i < step1.ObsFlat.Length; i++)
            {
                Assert.True(!float.IsNaN(step1.ObsFlat[i]) && !float.IsInfinity(step1.ObsFlat[i]));
            }

            Assert.False(step1.Steps[0].Terminated);
            Assert.False(step1.Steps[0].Truncated);
            Assert.False(step1.Steps[0].Done);
            Assert.True(!float.IsNaN(step1.Steps[0].Reward) && step1.Steps[0].Reward > 0f);

            Assert.True(step1.Steps[1].Terminated);
            Assert.False(step1.Steps[1].Truncated);
            Assert.True(step1.Steps[1].Done);
            Assert.Equal(-1.0f, step1.Steps[1].Reward, 5);

            Assert.False(step1.Steps[2].Done);

            // Step 2 & Step 3: env 2 hits truncation at step 3.
            env.StepAll(new float[] { 0.0f, 0.0f, 0.0f }).Unwrap();
            VecEnvStepResult step3 = env.StepAll(new float[] { 0.0f, 0.0f, 0.0f }).Unwrap();
            Assert.False(step3.Steps[2].Terminated);
            Assert.True(step3.Steps[2].Truncated);
            Assert.True(step3.Steps[2].Done);

            // Deterministic disposal frees native SyncVecEnv + GCHandle and is idempotent.
            env.Dispose();
            Assert.False(env.IsInitialized);
            env.Dispose();
            Assert.False(env.IsInitialized);
            Assert.Equal(SynopStatus.ErrInvalidArg, env.ResetAll().Error.Code);

            // Negative / zero dimension validation guard.
            using TestCartEnv badEnv = new TestCartEnv(numEnvs: 0, obsDim: 4, actionDim: 1);
            Assert.Equal(SynopStatus.ErrInvalidArg, badEnv.InitializeVecEnv().Error.Code);
            Assert.False(badEnv.IsInitialized);
        }
    }
}
