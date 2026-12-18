using UnrealBuildTool;

public class SynOPRuntime : ModuleRules
{
    public SynOPRuntime(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        CppStandard = CppStandardVersion.Cpp20;
        bEnableExceptions = false;
        bUseRTTI = false;

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "RenderCore",
            "RHI",
            "SynOPFFI",
        });

        PrivateDependencyModuleNames.AddRange(new string[]
        {
            "Projects",
        });
    }
}
