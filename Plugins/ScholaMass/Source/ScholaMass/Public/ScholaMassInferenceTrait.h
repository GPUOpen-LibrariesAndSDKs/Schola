// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "MassEntityTraitBase.h"
#include "ScholaMassInferenceTrait.generated.h"

struct FMassExecutionContext;
class UScholaMassPolicyAsset;

/** Native observation and action mapping shared by all entities using this class. */
UCLASS(Abstract, NotBlueprintable)
class SCHOLAMASS_API UScholaMassAgentAdapter : public UObject
{
	GENERATED_BODY()

public:
	/** Return a stable list of fragments used by the callbacks. Mass grants read/write access in both passes. */
	virtual TConstArrayView<const UScriptStruct*> GetRequiredFragments() const { return {}; }

	/** Can run in parallel across chunks. Write the full row and touch only this entity's declared fragments. */
	virtual void Observe(FMassExecutionContext& Context, int32 EntityIndex, TArrayView<float> Observation) const
		PURE_VIRTUAL(UScholaMassAgentAdapter::Observe, );

	/** Consume one fresh action. Touch only this entity's declared fragments. */
	virtual void Act(FMassExecutionContext& Context, int32 EntityIndex, TConstArrayView<float> Action) const
		PURE_VIRTUAL(UScholaMassAgentAdapter::Act, );

	/** Zero uses the standard ScholaMass gather budget. */
	UPROPERTY(EditDefaultsOnly, Category = "Schola|Mass", meta = (ClampMin = "0"))
	int32 MaxRowsPerFrame = 0;

	/** Optional Mass signal delivered after Act. */
	UPROPERTY(EditDefaultsOnly, Category = "Schola|Mass")
	FName ActionReadySignal = NAME_None;
};

/** Adds inference to an existing Mass Entity Config and its normal spawning path. */
UCLASS(meta = (DisplayName = "Schola Mass Inference"))
class SCHOLAMASS_API UScholaMassInferenceTrait : public UMassEntityTraitBase
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, Category = "Schola|Mass")
	TObjectPtr<UScholaMassPolicyAsset> Policy;

	UPROPERTY(EditAnywhere, Category = "Schola|Mass")
	TSubclassOf<UScholaMassAgentAdapter> Adapter;

protected:
	virtual void BuildTemplate(FMassEntityTemplateBuildContext& BuildContext, const UWorld& World) const override;
	virtual bool ValidateTemplate(const FMassEntityTemplateBuildContext& BuildContext, const UWorld& World,
		FAdditionalTraitRequirements& OutTraitRequirements) const override;
};
