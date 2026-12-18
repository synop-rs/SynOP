#pragma once

#if defined(__UNREAL__)
#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
#endif

/**
 * Runtime module for the SynOP Unreal Engine 5 plugin.
 * Manages explicit dynamic-library lifetime (`FPlatformProcess::GetDllHandle` / `FreeDllHandle`)
 * so UE5 Live Coding and Hot Reload cleanly load and unload `libsynop_ffi`.
 */
class FSynOPRuntimeModule
#if defined(__UNREAL__)
    : public IModuleInterface
#endif
{
public:
    virtual ~FSynOPRuntimeModule() = default;

    /** Loads the platform-specific `synop_ffi` shared library when dynamic loading is used. */
    virtual void StartupModule()
#if defined(__UNREAL__)
        override
#endif
        ;

    /** Releases the native library handle deterministically on module shutdown or reload. */
    virtual void ShutdownModule()
#if defined(__UNREAL__)
        override
#endif
        ;

    /** Returns true when a dynamic handle is loaded (or statically linked on iOS). */
    [[nodiscard]] bool IsNativeLibraryLoaded() const noexcept
    {
#if defined(__UNREAL__) && PLATFORM_IOS
        return true;
#else
        return NativeLibraryHandle != nullptr;
#endif
    }

private:
    void* NativeLibraryHandle = nullptr;
};
