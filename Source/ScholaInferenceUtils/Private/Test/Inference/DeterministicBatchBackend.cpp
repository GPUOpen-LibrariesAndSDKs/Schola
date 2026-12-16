// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Test/Inference/DeterministicBatchBackend.h"
#if WITH_DEV_AUTOMATION_TESTS
	#include "HAL/Event.h"
	#include "HAL/PlatformProcess.h"

class FDeterministicBatchContext : public IBatchInferenceContext
{
public:
	FDeterministicBatchContext(TSharedRef<FDeterministicBatchBackend> InBackend)
		: Backend(InBackend)
	{
	}

	virtual bool RunBatch(const float* Observations, int32 NumRows, float* Actions) override
	{
		FDeterministicBatchBackend& B = *Backend;
		if (bInUse.exchange(true))
		{
			B.bConcurrentContextUse.store(true);
		}

		B.Blocked.fetch_add(1);
		B.Gate->Wait();
		B.Blocked.fetch_sub(1);

		const FDeterministicBatchBackendSettings& S = B.Settings;
		if (!S.bFail)
		{
			for (int32 Row = 0; Row < NumRows; ++Row)
			{
				for (int32 Action = 0; Action < S.ActionSize; ++Action)
				{
					Actions[Row * S.ActionSize + Action] = FDeterministicBatchBackend::ExpectedAction(
						Observations + Row * S.ObservationSize, S.ObservationSize, Action);
				}
			}
		}

		bInUse.store(false);
		return !S.bFail;
	}

private:
	TSharedRef<FDeterministicBatchBackend> Backend;
	std::atomic<bool>					   bInUse{ false };
};

FDeterministicBatchBackend::FDeterministicBatchBackend(const FDeterministicBatchBackendSettings& InSettings)
	: Settings(InSettings)
{
	Gate = FPlatformProcess::GetSynchEventFromPool(true);
	Gate->Trigger();
}

FDeterministicBatchBackend::~FDeterministicBatchBackend()
{
	FPlatformProcess::ReturnSynchEventToPool(Gate);
}

TUniquePtr<IBatchInferenceContext> FDeterministicBatchBackend::CreateContext()
{
	return MakeUnique<FDeterministicBatchContext>(AsShared());
}

void FDeterministicBatchBackend::SetGateOpen(bool bOpen)
{
	if (bOpen)
	{
		Gate->Trigger();
	}
	else
	{
		Gate->Reset();
	}
}

bool FDeterministicBatchBackend::WaitForBlockedCalls(int32 Count, double TimeoutSeconds) const
{
	const double Deadline = FPlatformTime::Seconds() + TimeoutSeconds;
	while (Blocked.load() < Count)
	{
		if (FPlatformTime::Seconds() > Deadline)
		{
			return false;
		}
		FPlatformProcess::SleepNoStats(0.0002f);
	}
	return true;
}
#endif
