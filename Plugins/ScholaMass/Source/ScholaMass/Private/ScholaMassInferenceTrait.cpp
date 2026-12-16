// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "ScholaMassInferenceTrait.h"
#include "LogScholaMass.h"
#include "MassEntitySubsystem.h"
#include "MassEntityTemplateRegistry.h"
#include "ScholaMassAdapterProcessors.h"
#include "ScholaMassInferenceSubsystem.h"

namespace
{
	bool IsAdapterFragment(const UScriptStruct* Fragment)
	{
		return Fragment && Fragment->IsChildOf(FMassFragment::StaticStruct())
			&& Fragment != FScholaInferenceScheduleFragment::StaticStruct() && Fragment != FScholaInferenceStateFragment::StaticStruct();
	}
} // namespace

void UScholaMassInferenceTrait::BuildTemplate(FMassEntityTemplateBuildContext& BuildContext, const UWorld& World) const
{
	auto* AgentAdapter = Adapter.GetDefaultObject();
	if (!Policy || (!Policy->Config.Model && !Policy->Config.Provider) || !AgentAdapter || Adapter->HasAnyClassFlags(CLASS_Abstract))
	{
		return;
	}
	for (const auto* Fragment : AgentAdapter->GetRequiredFragments())
	{
		if (!IsAdapterFragment(Fragment))
		{
			return;
		}
		BuildContext.AddDependency(Fragment);
	}

	FScholaInferenceBucketFragment Bucket;
	Bucket.Adapter = AgentAdapter;
	if (BuildContext.IsInspectingData() || !World.IsGameWorld())
	{
		BuildContext.AddFragment<FScholaInferenceScheduleFragment>();
		BuildContext.AddFragment<FScholaInferenceStateFragment>();
		BuildContext.AddConstSharedFragment(FConstSharedStruct::Make(Bucket));
		return;
	}

	auto* Subsystem = World.GetSubsystem<UScholaMassInferenceSubsystem>();
	auto* EntitySubsystem = World.GetSubsystem<UMassEntitySubsystem>();
	if (!Subsystem || !EntitySubsystem || !IsInGameThread())
	{
		return;
	}
	auto& Manager = EntitySubsystem->GetMutableEntityManager();
	if (Manager.IsProcessing())
	{
		UE_LOG(LogScholaMass, Error, TEXT("Build the Mass entity template for %s before Mass processing"), *GetNameSafe(Policy));
		return;
	}
	FString	   Error;
	const auto Instance = Subsystem->CreateTraitPolicy(Policy->Config, *AgentAdapter, Error);
	if (!Instance.IsValid())
	{
		UE_LOG(LogScholaMass, Error, TEXT("Could not initialize ScholaMass policy %s: %s"), *GetNameSafe(Policy), *Error);
		return;
	}
	Bucket.BucketId = Instance.GetBucketId();
	BuildContext.AddFragment_GetRef<FScholaInferenceScheduleFragment>().PeriodSeconds = Instance.GetPeriodSeconds();
	BuildContext.AddFragment<FScholaInferenceStateFragment>();
	BuildContext.AddConstSharedFragment(Manager.GetOrCreateConstSharedFragment(Bucket));
}

bool UScholaMassInferenceTrait::ValidateTemplate(const FMassEntityTemplateBuildContext& BuildContext, const UWorld&,
	FAdditionalTraitRequirements&) const
{
	return BuildContext.HasConstSharedFragment<FScholaInferenceBucketFragment>();
}

UScholaMassAdapterGather::UScholaMassAdapterGather()
{
	bAutoRegisterWithProcessingPhases = false;
	bAllowMultipleInstances = true;
	ExecutionFlags = static_cast<uint8>(EProcessorExecutionFlags::AllNetModes);
}

void UScholaMassAdapterGather::SetAdapter(UScholaMassAgentAdapter& InAdapter)
{
	Adapter = &InAdapter;
	GlobalMaxRowsPerFrame = InAdapter.MaxRowsPerFrame;
}

void UScholaMassAdapterGather::ConfigureObservationRequirements(FMassEntityQuery& InQuery)
{
	for (const auto* Fragment : Adapter->GetRequiredFragments())
	{
		InQuery.AddRequirement(Fragment, EMassFragmentAccess::ReadWrite);
	}
}

void UScholaMassAdapterGather::WriteObservations(FMassExecutionContext& Context, const FScholaMassObservationRows& Rows)
{
	for (const auto& Row : Rows)
	{
		Adapter->Observe(Context, Row.EntityIndex, Row.Values);
	}
}

UScholaMassAdapterApply::UScholaMassAdapterApply()
{
	bAutoRegisterWithProcessingPhases = false;
	bAllowMultipleInstances = true;
	ExecutionFlags = static_cast<uint8>(EProcessorExecutionFlags::AllNetModes);
}

void UScholaMassAdapterApply::SetAdapter(UScholaMassAgentAdapter& InAdapter)
{
	Adapter = &InAdapter;
	ActionReadySignal = InAdapter.ActionReadySignal;
}

void UScholaMassAdapterApply::ConfigureActionRequirements(FMassEntityQuery& InQuery)
{
	for (const auto* Fragment : Adapter->GetRequiredFragments())
	{
		InQuery.AddRequirement(Fragment, EMassFragmentAccess::ReadWrite);
	}
}

void UScholaMassAdapterApply::ApplyActions(FMassExecutionContext& Context, const FScholaMassActionRows& Rows)
{
	for (const auto& Row : Rows)
	{
		Adapter->Act(Context, Row.EntityIndex, Row.Values);
	}
}
