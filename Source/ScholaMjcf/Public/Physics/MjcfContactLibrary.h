// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "Kismet/BlueprintFunctionLibrary.h"
#include "MjcfContactLibrary.generated.h"

/** Optional contact settings for worlds that simulate imported MJCF bodies. */
UCLASS()
class SCHOLAMJCF_API UMjcfContactLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Queues non-negative friction iteration counts for this world's Chaos solver, without changing global defaults.
	 * Applies to all contacts in that solver, not just MJCF bodies. Returns false if the world has no solver or the
	 * counts are invalid. Explicit global Chaos console overrides can take precedence.
	 *
	 * With the default Chaos solver, a positive position count and a zero velocity count make capsule contacts
	 * resolve sliding friction in the position pass. This can improve traction for robots with capsule foot colliders.
	 */
	UFUNCTION(BlueprintCallable, Category = "Schola|MJCF|Physics", meta = (WorldContext = "WorldContextObject"))
	static bool SetContactFrictionIterations(const UObject* WorldContextObject, int32 PositionIterations, int32 VelocityIterations);
};
