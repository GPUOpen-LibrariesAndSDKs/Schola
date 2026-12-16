// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "ScholaMassInferenceProcessors.h"
#include "ScholaMassAdapterProcessors.generated.h"

UCLASS()
class UScholaMassAdapterGather : public UScholaMassGatherProcessor
{
	GENERATED_BODY()

public:
	UScholaMassAdapterGather();
	void SetAdapter(UScholaMassAgentAdapter& InAdapter);

protected:
	virtual const UScholaMassAgentAdapter* GetAdapter() const override { return Adapter; }
	virtual void						   ConfigureObservationRequirements(FMassEntityQuery& InQuery) override;
	virtual void						   WriteObservations(FMassExecutionContext& Context, const FScholaMassObservationRows& Rows) override;

private:
	UPROPERTY()
	TObjectPtr<UScholaMassAgentAdapter> Adapter;
};

UCLASS()
class UScholaMassAdapterApply : public UScholaMassApplyProcessor
{
	GENERATED_BODY()

public:
	UScholaMassAdapterApply();
	void SetAdapter(UScholaMassAgentAdapter& InAdapter);

protected:
	virtual const UScholaMassAgentAdapter* GetAdapter() const override { return Adapter; }
	virtual void						   ConfigureActionRequirements(FMassEntityQuery& InQuery) override;
	virtual void						   ApplyActions(FMassExecutionContext& Context, const FScholaMassActionRows& Rows) override;

private:
	UPROPERTY()
	TObjectPtr<UScholaMassAgentAdapter> Adapter;
};
