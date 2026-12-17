#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Rl;
using SynOP.Safety;

namespace SynOP.Unity
{
    /// <summary>
    /// Base Unity `MonoBehaviour` for multi-agent real-time RL environments backed by Rust's `SynOP.Rl.SyncVecEnv`
    /// and IL2CPP AOT static callback trampolines. Subclass and implement `OnResetEnv` / `OnStepEnv`.
    /// </summary>
    public abstract class SynopVecEnvBehaviour : MonoBehaviour, IDisposable
    {
        [SerializeField] protected int _numEnvs = 1;
        [SerializeField] protected int _obsDim = 8;
        [SerializeField] protected int _actionDim = 4;

        private SyncVecEnv? _vecEnv;

        public int NumEnvs => _numEnvs;
        public int ObsDim => _obsDim;
        public int ActionDim => _actionDim;
        public bool IsInitialized => _vecEnv != null && _vecEnv.IsValid;

        /// <summary>Configures vectorized environment dimensions prior to `InitializeVecEnv`.</summary>
        protected void ConfigureDimensions(int numEnvs, int obsDim, int actionDim)
        {
            _numEnvs = numEnvs;
            _obsDim = obsDim;
            _actionDim = actionDim;
        }

        /// <summary>Populate initial observation for environment `envIndex` into `obsOut` (length == `ObsDim`).</summary>
        protected abstract SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut);

        /// <summary>Apply `action` (length == `ActionDim`) to `envIndex`, write next observation into `nextObsOut`, and return step outcome.</summary>
        protected abstract SynopResult<EnvStepOutput> OnStepEnv(int envIndex, ReadOnlySpan<float> action, Span<float> nextObsOut);

        protected virtual void OnEnable()
        {
            InitializeVecEnv();
        }

        protected virtual void OnDisable()
        {
            DisposeVecEnv();
        }

        protected virtual void OnDestroy()
        {
            DisposeVecEnv();
        }

        public SynopUnitResult InitializeVecEnv()
        {
            DisposeVecEnv();
            if (_numEnvs <= 0 || _obsDim <= 0 || _actionDim <= 0)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "numEnvs, obsDim, and actionDim must be > 0"));
            }

            SynopResult<SyncVecEnv> created = SyncVecEnv.Create(
                (nuint)_numEnvs,
                (nuint)_obsDim,
                (nuint)_actionDim,
                (nuint envIdx, ulong? seed, Span<float> obs) => OnResetEnv((int)envIdx, seed, obs),
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> nextObs) => OnStepEnv((int)envIdx, act, nextObs));
            if (created.IsErr)
            {
                return SynopUnitResult.Err(created.Error);
            }
            _vecEnv = created.Value;
            return SynopUnitResult.Ok();
        }

        public SynopResult<float[]> ResetAll(ulong? seed = null)
        {
            if (_vecEnv == null) return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "SyncVecEnv not initialized");
            return _vecEnv.ResetAll(seed);
        }

        public SynopResult<VecEnvStepResult> StepAll(ReadOnlySpan<float> actionsFlat)
        {
            if (_vecEnv == null) return SynopResult<VecEnvStepResult>.Err(SynopStatus.ErrInvalidArg, "SyncVecEnv not initialized");
            return _vecEnv.StepAll(actionsFlat);
        }

        public void DisposeVecEnv()
        {
            if (_vecEnv != null)
            {
                _vecEnv.Dispose();
                _vecEnv = null;
            }
        }

        public void Dispose()
        {
            DisposeVecEnv();
            GC.SuppressFinalize(this);
        }
    }
}
#endif
