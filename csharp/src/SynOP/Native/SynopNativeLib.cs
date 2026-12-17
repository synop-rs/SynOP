using System;
using System.IO;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    /// <summary>
    /// Native library resolution for both Unity (Mono / IL2CPP dynamic + iOS/WebGL __Internal staticlib)
    /// and standalone .NET 8+ hosts.
    /// </summary>
    public static class SynopNativeLib
    {
#if (UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR
        public const string LibName = "__Internal";
#else
        public const string LibName = "synop_ffi";
#endif

#if NET5_0_OR_GREATER
        private static int _resolverRegistered;

#pragma warning disable CA2255
        [System.Runtime.CompilerServices.ModuleInitializer]
#pragma warning restore CA2255
        internal static void EnsureInitialized()
        {
            if (System.Threading.Interlocked.Exchange(ref _resolverRegistered, 1) != 0)
            {
                return;
            }

            NativeLibrary.SetDllImportResolver(typeof(SynopNativeLib).Assembly, ResolveLibrary);
        }

        private static IntPtr ResolveLibrary(string libraryName, System.Reflection.Assembly assembly, DllImportSearchPath? searchPath)
        {
            if (libraryName != LibName)
            {
                return IntPtr.Zero;
            }

            string? envPath = Environment.GetEnvironmentVariable("SYNOP_FFI_PATH");
            if (!string.IsNullOrEmpty(envPath) && NativeLibrary.TryLoad(envPath, out IntPtr envHandle))
            {
                return envHandle;
            }

            if (NativeLibrary.TryLoad(libraryName, assembly, searchPath, out IntPtr defaultHandle))
            {
                return defaultHandle;
            }

            string fileName = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                ? "synop_ffi.dll"
                : RuntimeInformation.IsOSPlatform(OSPlatform.OSX)
                    ? "libsynop_ffi.dylib"
                    : "libsynop_ffi.so";

            // Walk upward from AppContext.BaseDirectory to locate target/debug or target/release in workspace dev builds.
            DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
            for (int depth = 0; depth < 8 && dir != null; depth++, dir = dir.Parent)
            {
                string debugCandidate = Path.Combine(dir.FullName, "target", "debug", fileName);
                if (File.Exists(debugCandidate) && NativeLibrary.TryLoad(debugCandidate, out IntPtr debugHandle))
                {
                    return debugHandle;
                }

                string releaseCandidate = Path.Combine(dir.FullName, "target", "release", fileName);
                if (File.Exists(releaseCandidate) && NativeLibrary.TryLoad(releaseCandidate, out IntPtr releaseHandle))
                {
                    return releaseHandle;
                }
            }

            return IntPtr.Zero;
        }
#else
        internal static void EnsureInitialized()
        {
            // Unity resolves Plugins/<Platform>/libsynop_ffi.* or __Internal automatically.
        }
#endif
    }
}
