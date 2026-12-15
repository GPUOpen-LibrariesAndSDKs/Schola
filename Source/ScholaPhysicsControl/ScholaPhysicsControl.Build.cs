// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using UnrealBuildTool;

/// <summary>
/// Build configuration for the ScholaPhysicsControl module.
///
/// Provides Schola agents built on top of the engine's PhysicsControl plugin, intended
/// for training physics-based characters (SkeletalMeshes driven by PD controls).
/// </summary>
public class ScholaPhysicsControl : ModuleRules
{
    public ScholaPhysicsControl(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

        if (System.Environment.GetEnvironmentVariable("SCHOLA_MEASURE_CPP_COVERAGE") == "1")
        {
            OptimizeCode = CodeOptimization.Never;
        }

        PublicDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "Engine",
            "Schola",               // IAgent, Spaces, Points
            "PhysicsControl"        // UPhysicsControlComponent
        });

        PrivateDependencyModuleNames.AddRange(new string[] {
            "PhysicsCore"
        });
    }
}
