using System;

namespace SynOP.Safety
{
    /// <summary>
    /// Zero-exception stack-allocated result mirroring C++20 `synop::Expected&lt;T&gt;`
    /// for Unity frame loops and IL2CPP hot paths.
    /// </summary>
    public readonly struct SynopResult<T>
    {
        private readonly T _value;
        private readonly SynopError _error;
        private readonly bool _hasValue;

        private SynopResult(T value)
        {
            _value = value;
            _error = default;
            _hasValue = true;
        }

        private SynopResult(SynopError error)
        {
            _value = default!;
            _error = error;
            _hasValue = false;
        }

        public bool IsOk => _hasValue;
        public bool IsErr => !_hasValue;
        public SynopError Error => _error;

        public T Value => _hasValue ? _value : throw new SynopException(_error);

        public T Unwrap() => Value;

        public bool TryGetValue(out T value)
        {
            value = _value;
            return _hasValue;
        }

        public static SynopResult<T> Ok(T value) => new SynopResult<T>(value);
        public static SynopResult<T> Err(SynopError error) => new SynopResult<T>(error);
        public static SynopResult<T> Err(SynopStatus code, string message) => new SynopResult<T>(new SynopError(code, message));
        public static SynopResult<T> FromLastError(uint statusCode) => new SynopResult<T>(SynopError.FromLastError(statusCode));
    }

    /// <summary>Zero-exception void result mirroring C++20 `synop::Expected&lt;void&gt;`.</summary>
    public readonly struct SynopUnitResult
    {
        private readonly SynopError _error;
        private readonly bool _isOk;

        private SynopUnitResult(bool isOk, SynopError error)
        {
            _isOk = isOk;
            _error = error;
        }

        public bool IsOk => _isOk;
        public bool IsErr => !_isOk;
        public SynopError Error => _error;

        public void Unwrap()
        {
            if (!_isOk)
            {
                throw new SynopException(_error);
            }
        }

        public static SynopUnitResult Ok() => new SynopUnitResult(true, default);
        public static SynopUnitResult Err(SynopError error) => new SynopUnitResult(false, error);
        public static SynopUnitResult FromLastError(uint statusCode) => new SynopUnitResult(false, SynopError.FromLastError(statusCode));
    }
}
