using System;
using System.Text;
using SynOP.Native;

namespace SynOP.Safety
{
    /// <summary>Matches `SynopStatus` constants in `cpp/include/synop/synop_c.h`.</summary>
    public enum SynopStatus : uint
    {
        Ok = 0u,
        ErrNullPointer = 1u,
        ErrInvalidArg = 2u,
        ErrNonFinite = 3u,
        ErrOutOfDomain = 4u,
        ErrCompute = 5u,
        ErrRl = 6u,
        ErrPanic = 255u,
    }

    /// <summary>Lightweight error value populated from Rust's 1032B Copy TLS PanicFirewall.</summary>
    public readonly struct SynopError
    {
        public readonly SynopStatus Code;
        public readonly string Message;

        public SynopError(SynopStatus code, string message)
        {
            Code = code;
            Message = message ?? string.Empty;
        }

        public static unsafe SynopError FromLastError(uint statusCode)
        {
            nuint len = 0;
            byte* ptr = NativeMethodsCore.synop_last_error_utf8(&len);
            string msg = (ptr != null && len > 0)
                ? Encoding.UTF8.GetString(ptr, checked((int)len))
                : string.Empty;
            return new SynopError((SynopStatus)statusCode, msg);
        }

        public override string ToString()
        {
            return string.IsNullOrEmpty(Message) ? Code.ToString() : Code.ToString() + ": " + Message;
        }
    }

    /// <summary>Optional exception thrown only when caller explicitly invokes `.Unwrap()`.</summary>
    public sealed class SynopException : Exception
    {
        public SynopStatus StatusCode { get; }

        public SynopException(SynopError error)
            : base(error.ToString())
        {
            StatusCode = error.Code;
        }
    }
}
