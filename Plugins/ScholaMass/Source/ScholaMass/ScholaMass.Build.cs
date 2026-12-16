// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using UnrealBuildTool;

public class ScholaMass : ModuleRules
{
    public ScholaMass(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        if (System.Environment.GetEnvironmentVariable("SCHOLA_MEASURE_CPP_COVERAGE") == "1")
        {
            OptimizeCode = CodeOptimization.Never;
        }

        PublicDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "Engine",
            "MassCore",
            "MassEntity",
            "MassSignals",
            "MassSpawner",
            "Schola",
            "ScholaInferenceUtils",
            "NNE"
        });

        PrivateDependencyModuleNames.AddRange(new string[] { "ScholaNNE", "MassSimulation" });
    }
}
