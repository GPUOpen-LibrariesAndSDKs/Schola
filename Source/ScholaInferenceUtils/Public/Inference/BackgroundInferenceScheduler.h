// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Inference/BackgroundInferenceTypes.h"
#include "Inference/BatchInferenceBackend.h"

struct FNPCBackgroundSubmitOptions
{
	/** Negative uses the scheduler default. Zero disables expiry. */
	float  MaxAgeMs = -1;
	uint64 UserTag = 0;
	/** Timestamp from FPlatformTime::Seconds() before observation gathering. */
	TOptional<double> ObservedAt;
};

struct FNPCBackgroundResult
{
	int32 ActionSize = 0;
	/** Flat action rows in submission order. */
	TArray<float> Actions;
	uint64		  UserTag = 0;
};

class FNPCBackgroundSchedulerImpl;

/** Bounded requests for one model, scheduled by Unreal's task concurrency limiter. */
class SCHOLAINFERENCEUTILS_API FNPCBackgroundScheduler
{
public:
	static TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> Create(const FNPCBackgroundSchedulerSettings& Settings,
		const TSharedRef<IBatchInferenceBackend>& Backend, FString* OutError = nullptr);
	~FNPCBackgroundScheduler();

	ENPCBackgroundStatus Submit(TConstArrayView<float> Observations, const FNPCBackgroundSubmitOptions& Options, FNPCBackgroundRequest& OutRequest);
	/** Reserve capacity and fill the input buffer synchronously before inference is dispatched. */
	ENPCBackgroundStatus SubmitWith(int32 Rows, TFunctionRef<void(TArrayView<float>)> Fill,
		const FNPCBackgroundSubmitOptions& Options, FNPCBackgroundRequest& OutRequest);
	ENPCBackgroundStatus GetStatus(FNPCBackgroundRequest Request) const;
	/** Consume a finished request once. Pending leaves the output unchanged. */
	ENPCBackgroundStatus Consume(FNPCBackgroundRequest Request, FNPCBackgroundResult& OutResult);
	/** Discard a request. Capacity is held until any running batches finish. */
	bool Cancel(FNPCBackgroundRequest Request);
	/** Stop accepting work and discard results. Native calls retain their buffers until they return. */
	void Close();
	/** Close and wait for outstanding model calls. */
	void								   Shutdown();
	bool								   IsShuttingDown() const;
	FNPCBackgroundStats					   GetStats() const;
	int32								   GetObservationSize() const;
	int32								   GetActionSize() const;
	const FNPCBackgroundSchedulerSettings& GetSettings() const;

private:
	explicit FNPCBackgroundScheduler(TSharedRef<FNPCBackgroundSchedulerImpl, ESPMode::ThreadSafe> InImpl);
	TSharedRef<FNPCBackgroundSchedulerImpl, ESPMode::ThreadSafe> Impl;
};
