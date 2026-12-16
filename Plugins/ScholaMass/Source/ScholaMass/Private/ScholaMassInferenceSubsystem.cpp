// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#include "ScholaMassInferenceSubsystem.h"
#include "Engine/World.h"
#include "MassEntitySubsystem.h"
#include "MassSimulationSubsystem.h"
#include "ScholaMassAdapterProcessors.h"
#include "ScholaMassInferenceTrait.h"
#include "Misc/ScopeLock.h"
void UScholaMassInferenceSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);
	Collection.InitializeDependency<UMassSimulationSubsystem>();
	OverrideSubsystemTraits<UScholaMassInferenceSubsystem>(Collection);
	bInitialized.Store(true);
}
bool UScholaMassInferenceSubsystem::OwnsManager(const FMassEntityManager& Manager) const
{
	const UWorld* World = GetWorld();
	const auto*	  Entities = World ? World->GetSubsystem<UMassEntitySubsystem>() : nullptr;
	return Entities && &Entities->GetEntityManager() == &Manager;
}

int32 UScholaMassInferenceSubsystem::AcquireBucket(UNPCBackgroundBackendProvider& Provider,
	const FInteractionDefinition& Definition, const FNPCBackgroundSchedulerSettings& Settings, FString& OutError, int32 RowsPerFrame, int32 ExpectedObservations, int32 ExpectedActions, const UScholaMassAgentAdapter* Adapter)
{
	check(IsInGameThread());
	FScopeLock Lock(&Mutex);
	if (!bInitialized.Load())
	{
		OutError = TEXT("The Mass inference subsystem is not initialized");
		return INDEX_NONE;
	}
	const int32	  AdmissionCap = RowsPerFrame > 0 ? FMath::Min(RowsPerFrame, Settings.MaxPendingRows) : Settings.MaxPendingRows;
	const FString Variant = FString::Printf(TEXT("%d:%s"), AdmissionCap, *GetPathNameSafe(Adapter));
	return Bridge.AcquireBucket(Provider, Definition, Settings, OutError, Variant, AdmissionCap, ExpectedObservations, ExpectedActions);
}
FScholaMassPolicy UScholaMassInferenceSubsystem::CreateTraitPolicy(const FScholaMassPolicyConfig& Config, UScholaMassAgentAdapter& Adapter, FString& OutError)
{
	auto* Simulation = GetWorld()->GetSubsystem<UMassSimulationSubsystem>();
	if (!Simulation)
	{
		OutError = TEXT("The Mass simulation subsystem is unavailable");
		return {};
	}
	const auto Policy = CreatePolicyInternal(Config, OutError, &Adapter);
	if (Policy.IsValid() && !RegisteredAdapters.Contains(&Adapter))
	{
		auto* Gather = NewObject<UScholaMassAdapterGather>(this);
		auto* Apply = NewObject<UScholaMassAdapterApply>(this);
		Gather->SetAdapter(Adapter);
		Apply->SetAdapter(Adapter);
		AdapterProcessors.Add(Gather);
		AdapterProcessors.Add(Apply);
		RegisteredAdapters.Add(&Adapter);
		Simulation->RegisterDynamicProcessor(*Apply);
		Simulation->RegisterDynamicProcessor(*Gather);
	}
	return Policy;
}

void UScholaMassInferenceSubsystem::Deinitialize()
{
	bInitialized.Store(false);
	FScopeLock Lock(&Mutex);
	Bridge.Shutdown();
	Super::Deinitialize();
}
