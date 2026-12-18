using System.IO;
using UnrealBuildTool;

public class SynOPFFI : ModuleRules
{
    public SynOPFFI(ReadOnlyTargetRules Target) : base(Target)
    {
        Type = ModuleType.External;

        string IncludeDir = Path.Combine(ModuleDirectory, "Include");
        string GeneratedIncludeDir = Path.Combine(ModuleDirectory, "GeneratedInclude");
        string LibRootDir = Path.Combine(ModuleDirectory, "Lib");

        PublicIncludePaths.Add(IncludeDir);
        PublicIncludePaths.Add(GeneratedIncludeDir);

        if (Target.Platform == UnrealTargetPlatform.Win64)
        {
            string Win64LibDir = Path.Combine(LibRootDir, "Win64");
            string ImportLib = Path.Combine(Win64LibDir, "synop_ffi.dll.lib");
            string RuntimeDll = Path.Combine(Win64LibDir, "synop_ffi.dll");

            PublicAdditionalLibraries.Add(ImportLib);
            PublicDelayLoadDLLs.Add("synop_ffi.dll");
            RuntimeDependencies.Add("$(BinaryOutputDir)/synop_ffi.dll", RuntimeDll);
        }
        else if (Target.Platform == UnrealTargetPlatform.Linux)
        {
            string LinuxLibDir = Path.Combine(LibRootDir, "Linux");
            string SharedLib = Path.Combine(LinuxLibDir, "libsynop_ffi.so");

            PublicAdditionalLibraries.Add(SharedLib);
            PublicRuntimeLibraryPaths.Add(LinuxLibDir);
            RuntimeDependencies.Add("$(BinaryOutputDir)/libsynop_ffi.so", SharedLib);
        }
        else if (Target.Platform == UnrealTargetPlatform.Mac)
        {
            string MacLibDir = Path.Combine(LibRootDir, "Mac");
            string Dylib = Path.Combine(MacLibDir, "libsynop_ffi.dylib");

            PublicAdditionalLibraries.Add(Dylib);
            PublicDelayLoadDLLs.Add("libsynop_ffi.dylib");
            RuntimeDependencies.Add("$(BinaryOutputDir)/libsynop_ffi.dylib", Dylib);
        }
        else if (Target.Platform == UnrealTargetPlatform.Android)
        {
            string AndroidLibDir = Path.Combine(LibRootDir, "Android");
            string SharedLib = Path.Combine(AndroidLibDir, "libsynop_ffi.so");

            PublicAdditionalLibraries.Add(SharedLib);
            RuntimeDependencies.Add(SharedLib);
        }
        else if (Target.Platform == UnrealTargetPlatform.IOS)
        {
            string IosLibDir = Path.Combine(LibRootDir, "IOS");
            string StaticLib = Path.Combine(IosLibDir, "libsynop_ffi.a");

            PublicAdditionalLibraries.Add(StaticLib);
        }
    }
}
