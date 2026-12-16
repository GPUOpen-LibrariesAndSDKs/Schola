// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once
#if WITH_DEV_AUTOMATION_TESTS

	#include "CoreMinimal.h"
	#include "Inference/BatchInferenceBackend.h"
	#include <atomic>

struct FDeterministicBatchBackendSettings
{
	int32 ObservationSize = 4;
	int32 ActionSize = 2;
	bool  bFail = false;
};

/** Test backend with a gate and the known output 2 * Observation[j % ObservationSize] + j. */
class SCHOLAINFERENCEUTILS_API FDeterministicBatchBackend : public IBatchInferenceBackend, public TSharedFromThis<FDeterministicBatchBackend>
{
public:
	explicit FDeterministicBatchBackend(const FDeterministicBatchBackendSettings& InSettings);
	virtual ~FDeterministicBatchBackend() override;

	virtual int32							   GetObservationSize() const override { return Settings.ObservationSize; }
	virtual int32							   GetActionSize() const override { return Settings.ActionSize; }
	virtual TUniquePtr<IBatchInferenceContext> CreateContext() override;

	/** Reference output for one row. */
	static float ExpectedAction(const float* ObservationRow, int32 ObservationSize, int32 ActionIndex)
	{
		return 2.0f * ObservationRow[ActionIndex % ObservationSize] + static_cast<float>(ActionIndex);
	}

	/** While closed, every RunBatch call blocks until the gate opens. Open by default. */
	void SetGateOpen(bool bOpen);
	/** Waits until at least Count calls are blocked at the closed gate. */
	bool WaitForBlockedCalls(int32 Count, double TimeoutSeconds = 5.0) const;

	/** True if any single context was ever entered by two threads at once. */
	bool HadConcurrentContextUse() const { return bConcurrentContextUse.load(); }

private:
	friend class FDeterministicBatchContext;
	FDeterministicBatchBackendSettings Settings;
	FEvent*							   Gate = nullptr;
	std::atomic<int32>				   Blocked{ 0 };
	std::atomic<bool>				   bConcurrentContextUse{ false };
};
#endif
