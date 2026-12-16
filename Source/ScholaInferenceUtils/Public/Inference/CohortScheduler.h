// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#pragma once
#include "CoreMinimal.h"
#include "CohortScheduler.generated.h"

UENUM(BlueprintType)
enum class ENPCPhaseLayout : uint8
{
	ModelAware,
	PerEntityUniform
};
