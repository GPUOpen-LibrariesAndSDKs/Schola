// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "MassEntityTemplateRegistry.h"
#include "MassExecutionContext.h"
#include "ScholaMassInferenceTrait.h"
#include "ScholaMassTraitTestTypes.generated.h"

USTRUCT()
struct FScholaMassTraitTestFragment : public FMassFragment
{
	GENERATED_BODY()

	float Input = 3;
	float Output = 0;
};

UCLASS()
class UScholaMassTraitTestData : public UMassEntityTraitBase
{
	GENERATED_BODY()

	void BuildTemplate(FMassEntityTemplateBuildContext& Context, const UWorld&) const override
	{
		Context.AddFragment<FScholaMassTraitTestFragment>();
	}
};

UCLASS()
class UScholaMassTraitTestAdapter : public UScholaMassAgentAdapter
{
	GENERATED_BODY()

	TConstArrayView<const UScriptStruct*> GetRequiredFragments() const override
	{
		static const UScriptStruct* const Fragments[] = { FScholaMassTraitTestFragment::StaticStruct() };
		return Fragments;
	}

	void Observe(FMassExecutionContext& Context, int32 Index, TArrayView<float> Row) const override
	{
		Row[0] = Context.GetFragmentView<FScholaMassTraitTestFragment>()[Index].Input;
	}

	void Act(FMassExecutionContext& Context, int32 Index, TConstArrayView<float> Row) const override
	{
		Context.GetMutableFragmentView<FScholaMassTraitTestFragment>()[Index].Output = Row[0];
	}
};

UCLASS()
class UScholaMassTraitTestOtherAdapter : public UScholaMassTraitTestAdapter
{
	GENERATED_BODY()

	void Act(FMassExecutionContext& Context, int32 Index, TConstArrayView<float> Row) const override
	{
		Context.GetMutableFragmentView<FScholaMassTraitTestFragment>()[Index].Output = Row[0] + 100;
	}
};
