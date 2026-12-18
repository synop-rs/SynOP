#include "SynOPRuntimeModule.h"

#if defined(__UNREAL__)
#include "HAL/PlatformProcess.h"
#include "Interfaces/IPluginManager.h"
#include "Logging/LogMacros.h"
#include "Misc/Paths.h"

DEFINE_LOG_CATEGORY_STATIC(LogSynOPRuntime, Log, All);
#endif

void FSynOPRuntimeModule::StartupModule()
{
#if defined(__UNREAL__)
    if (NativeLibraryHandle != nullptr)
    {
        return;
    }

#if PLATFORM_IOS
    // iOS links `libsynop_ffi.a` statically via SynOPFFI.Build.cs.
    UE_LOG(LogSynOPRuntime, Log, TEXT("SynOPRuntime started with statically linked libsynop_ffi.a."));
    return;
#else
    TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("SynOP"));
    if (!Plugin.IsValid())
    {
        UE_LOG(LogSynOPRuntime, Error, TEXT("SynOPRuntime failed to locate SynOP plugin descriptor."));
        return;
    }

    const FString BaseDir = Plugin->GetBaseDir();
    FString LibraryPath;

#if PLATFORM_WINDOWS
    LibraryPath = FPaths::Combine(*BaseDir, TEXT("Source/ThirdParty/SynOPFFI/Lib/Win64/synop_ffi.dll"));
#elif PLATFORM_LINUX
    LibraryPath = FPaths::Combine(*BaseDir, TEXT("Source/ThirdParty/SynOPFFI/Lib/Linux/libsynop_ffi.so"));
#elif PLATFORM_MAC
    LibraryPath = FPaths::Combine(*BaseDir, TEXT("Source/ThirdParty/SynOPFFI/Lib/Mac/libsynop_ffi.dylib"));
#elif PLATFORM_ANDROID
    LibraryPath = TEXT("libsynop_ffi.so");
#endif

    if (LibraryPath.IsEmpty())
    {
        UE_LOG(LogSynOPRuntime, Warning, TEXT("SynOPRuntime has no configured dynamic library path for this platform."));
        return;
    }

#if defined(UE_BUILD_DEVELOPMENT) && UE_BUILD_DEVELOPMENT
    UE_LOG(LogSynOPRuntime, Log, TEXT("SynOPRuntime loading native library (Development/LiveCoding safe): %s"), *LibraryPath);
#endif

    NativeLibraryHandle = FPlatformProcess::GetDllHandle(*LibraryPath);
    if (NativeLibraryHandle == nullptr)
    {
        UE_LOG(LogSynOPRuntime, Error, TEXT("SynOPRuntime failed to load native library: %s"), *LibraryPath);
    }
#endif
#endif
}

void FSynOPRuntimeModule::ShutdownModule()
{
#if defined(__UNREAL__)
    if (NativeLibraryHandle != nullptr)
    {
        FPlatformProcess::FreeDllHandle(NativeLibraryHandle);
        NativeLibraryHandle = nullptr;
    }
#endif
}

#if defined(__UNREAL__)
IMPLEMENT_MODULE(FSynOPRuntimeModule, SynOPRuntime)
#endif
