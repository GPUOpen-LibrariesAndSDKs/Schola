// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#pragma once
#include "CoreMinimal.h"
#include "Inference/BatchInferenceBackend.h"
#include "NPCBackgroundBackendProvider.generated.h"

UCLASS(Abstract, EditInlineNew, BlueprintType)
class SCHOLAINFERENCEUTILS_API UNPCBackgroundBackendProvider : public UObject
{
	GENERATED_BODY()
public:
	/** Called on the game thread, before workers are started. */
	virtual TSharedPtr<IBatchInferenceBackend> CreateBackend(FString& OutError)
		PURE_VIRTUAL(UNPCBackgroundBackendProvider::CreateBackend, return nullptr;);
	virtual FString GetBucketKey() const { return GetPathName(); }
};
