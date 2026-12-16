// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#pragma once
#include "Inference/CohortScheduler.h"
/** Phase allocator serialized by the owning subsystem, shared by all adapters to a model bucket. */
class FNPCCohortScheduler
{
public:
	static constexpr double DefaultReferenceHz = 60.0;
	static constexpr double DueTimeToleranceSeconds = 1e-6;

	explicit FNPCCohortScheduler(uint32 InOffset = 0, double InReferenceHz = DefaultReferenceHz)
		: Offset(InOffset)
		, ReferenceHz(FMath::IsFinite(InReferenceHz) && InReferenceHz > 0 ? InReferenceHz : DefaultReferenceHz)
	{
	}
	int32  Acquire(float Period, ENPCPhaseLayout Layout, uint32 Key);
	void   Release(float Period, int32 Slot);
	double NextDue(float Period, int32 Slot, double Now);
	int32  NumSlots(float Period) const
	{
		constexpr double MaxSlots = 256.0;
		return FMath::IsFinite(Period) ? FMath::RoundToInt(FMath::Clamp(Period * ReferenceHz, 1.0, MaxSlots)) : 1;
	}

private:
	TMap<int32, TArray<int32>> Loads;
	uint32					   Offset = 0;
	const double			   ReferenceHz;
	double					   Epoch = 0;
	bool					   bHaveEpoch = false;
};
