// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "Engine/DeveloperSettings.h"
#include "ScholaInferenceSettings.generated.h"

/** Startup memory and concurrency budgets for Schola inference. */
UCLASS(config = Engine, defaultconfig, meta = (DisplayName = "Schola Inference"))
class SCHOLAINFERENCEUTILS_API UScholaInferenceSettings : public UDeveloperSettings
{
	GENERATED_BODY()

public:
	/** Shared capacity for pending observation and action tensors across the process. */
	UPROPERTY(Config, EditAnywhere, Category = "Background Inference", meta = (ClampMin = 1, ConfigRestartRequired = true))
	int32 MaxProcessTensorMiB = 256;

	/** Shared count of worker model contexts across the process. */
	UPROPERTY(Config, EditAnywhere, Category = "Background Inference", meta = (ClampMin = 1, ConfigRestartRequired = true))
	int32 MaxProcessWorkerContexts = 64;

	/** Total active inference bindings allowed in each Mass world. */
	UPROPERTY(Config, EditAnywhere, Category = "Mass", meta = (ClampMin = 1, ConfigRestartRequired = true))
	int32 MaxWorldBindings = 131072;

	/** Reserved held-action payload per Mass world. */
	UPROPERTY(Config, EditAnywhere, Category = "Mass", meta = (ClampMin = 1, ConfigRestartRequired = true))
	int32 MaxWorldActionMiB = 64;
};
