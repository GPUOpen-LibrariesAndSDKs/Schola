// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "Inference/NPCBackgroundBackendProvider.h"
#include "NNEModelData.h"
#include "NNEBatchBackendProvider.generated.h"

/** CPU ONNX Runtime provider for models with one flat float observation and action per entity. */
UCLASS()
class SCHOLANNE_API UNNEBatchBackendProvider : public UNPCBackgroundBackendProvider
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference")
	TObjectPtr<UNNEModelData> ModelData;

	TSharedPtr<IBatchInferenceBackend> CreateBackend(FString& OutError) override;
	FString							   GetBucketKey() const override;
};
