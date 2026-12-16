// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#pragma once
#include "Mass/EntityFragments.h"
#include "ScholaInferenceFragments.generated.h"

class UScholaMassAgentAdapter;

USTRUCT()
struct SCHOLAMASS_API FScholaInferenceScheduleFragment : public FMassFragment
{
	GENERATED_BODY()
	static constexpr float MinPeriod = .001f, MaxPeriod = 100.f;
	static bool			   IsValidPeriod(float Period) { return Period >= MinPeriod && Period <= MaxPeriod; }

	static constexpr float DefaultPeriodSeconds = 1.f;
	float				   PeriodSeconds = DefaultPeriodSeconds;
	double				   NextDueTime = 0;
	uint16				   PhaseSlot = 0;
};
USTRUCT()
struct SCHOLAMASS_API FScholaInferenceStateFragment : public FMassFragment
{
	GENERATED_BODY()
	int32  Slot = INDEX_NONE;
	uint64 SlotSerial = 0, AppliedSerial = 0;
};
USTRUCT()
struct SCHOLAMASS_API FScholaInferenceBucketFragment : public FMassConstSharedFragment
{
	GENERATED_BODY()
	UPROPERTY()
	int32 BucketId = INDEX_NONE;

	UPROPERTY()
	TObjectPtr<UScholaMassAgentAdapter> Adapter;
};
static_assert(std::is_trivially_copyable_v<FScholaInferenceScheduleFragment>);
static_assert(std::is_trivially_copyable_v<FScholaInferenceStateFragment>);
