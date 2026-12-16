// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Inference/BackgroundInferenceScheduler.h"
#include "Inference/ScholaInferenceSettings.h"
#include "Algo/AllOf.h"
#include "Tasks/TaskConcurrencyLimiter.h"
#include "Misc/ScopeLock.h"
#include <algorithm>
#include <atomic>
#include <limits>

namespace
{
	std::atomic<int64> NextRequestId{ 1 };
	FCriticalSection   BudgetMutex;
	int64			   ReservedBytes = 0;
	int32			   ReservedContexts = 0;

	struct FInferenceBudget
	{
		int64 Bytes = 0;
		int32 Contexts = 0;

		bool Reserve(int64 InBytes, int32 InContexts)
		{
			FScopeLock		   Lock(&BudgetMutex);
			static const int64 MaxBytes = int64(FMath::Max(1, GetDefault<UScholaInferenceSettings>()->MaxProcessTensorMiB)) * 1024 * 1024;
			static const int32 MaxContexts = FMath::Max(1, GetDefault<UScholaInferenceSettings>()->MaxProcessWorkerContexts);
			if (InBytes > MaxBytes - ReservedBytes || InContexts > MaxContexts - ReservedContexts)
			{
				return false;
			}
			Bytes = InBytes;
			Contexts = InContexts;
			ReservedBytes += Bytes;
			ReservedContexts += Contexts;
			return true;
		}

		~FInferenceBudget()
		{
			FScopeLock Lock(&BudgetMutex);
			ReservedBytes -= Bytes;
			ReservedContexts -= Contexts;
		}
	};
} // namespace

class FNPCBackgroundSchedulerImpl : public TSharedFromThis<FNPCBackgroundSchedulerImpl, ESPMode::ThreadSafe>
{
public:
	struct FRequest
	{
		int64				 Id = 0;
		int32				 Rows = 0;
		int32				 NextRow = 0;
		int32				 JobsRemaining = 0;
		uint64				 UserTag = 0;
		double				 Deadline = 0;
		double				 ObservedAt = 0;
		bool				 bDiscard = false;
		ENPCBackgroundStatus Status = ENPCBackgroundStatus::Pending;
		TArray<float>		 Input, Output;
	};

	explicit FNPCBackgroundSchedulerImpl(const FNPCBackgroundSchedulerSettings& InSettings, int32 Inputs, int32 Outputs, const TSharedRef<IBatchInferenceBackend>& InBackend)
		: Settings(InSettings), ObsSize(Inputs), ActSize(Outputs), BatchSize(InSettings.MaxBatchSize), Backend(InBackend), Tasks(InSettings.WorkerCount, UE::Tasks::ETaskPriority::BackgroundNormal)
	{
	}

	void Retire(FRequest& Request)
	{
		Stats.PendingRows -= Request.Rows;
		--PendingRequests;
		Requests.Remove(Request.Id);
	}

	void Finish(FRequest& Request)
	{
		if (Request.JobsRemaining != 0)
		{
			return;
		}
		if (Request.bDiscard)
		{
			Retire(Request);
			return;
		}
		switch (Request.Status)
		{
			case ENPCBackgroundStatus::Failed:
				Stats.FailedRows += Request.Rows;
				break;
			case ENPCBackgroundStatus::Expired:
				Stats.ExpiredRows += Request.Rows;
				break;
			default:
				Request.Status = ENPCBackgroundStatus::Completed;
				Stats.CompletedRows += Request.Rows;
				break;
		}
	}

	void Expire(FRequest& Request) const
	{
		const double Now = FPlatformTime::Seconds();
		if (Request.Status == ENPCBackgroundStatus::Pending && (Now < Request.ObservedAt || (Request.Deadline > 0 && Now >= Request.Deadline)))
		{
			Request.Status = ENPCBackgroundStatus::Expired;
		}
	}

	// Each limiter slot owns one model context. A job can process multiple slices.
	void Launch(FRequest& Request)
	{
		Request.JobsRemaining = FMath::Min(Contexts.Num(), FMath::DivideAndRoundUp(int64(Request.Rows), int64(BatchSize)));
		for (int32 Job = 0; Job < Request.JobsRemaining; ++Job)
		{
			Tasks.Push(TEXT("Schola.Inference"), [Self = AsShared(), RequestPtr = &Request](uint32 Slot) {
				Self->Run(*RequestPtr, Slot);
			});
		}
	}

	void Run(FRequest& Request, uint32 ContextIndex)
	{
		FScopeLock Lock(&Mutex);
		while (!Request.bDiscard && Request.NextRow < Request.Rows)
		{
			Expire(Request);
			if (Request.Status != ENPCBackgroundStatus::Pending)
			{
				break;
			}
			const int32 Start = Request.NextRow;
			const int32 Count = FMath::Min(BatchSize, Request.Rows - Start);
			Request.NextRow += Count;
			bool bSucceeded;
			{
				FScopeUnlock Unlock(&Mutex);
				auto		 Output = MakeArrayView(Request.Output).Slice(Start * ActSize, Count * ActSize);
				std::fill_n(Output.GetData(), Output.Num(), std::numeric_limits<float>::quiet_NaN());
				bSucceeded = Contexts[ContextIndex]->RunBatch(Request.Input.GetData() + Start * ObsSize, Count, Output.GetData())
					&& Algo::AllOf(Output, [](float Value) { return FMath::IsFinite(Value); });
			}
			++Stats.BackendCalls;
			Stats.BackendRows += Count;
			if (!bSucceeded && Request.Status == ENPCBackgroundStatus::Pending)
			{
				Request.Status = ENPCBackgroundStatus::Failed;
			}
			Expire(Request);
		}
		--Request.JobsRemaining;
		Finish(Request);
	}

	FInferenceBudget						   Budget;
	const FNPCBackgroundSchedulerSettings	   Settings;
	const int32								   ObsSize, ActSize, BatchSize;
	TSharedRef<IBatchInferenceBackend>		   Backend;
	mutable FCriticalSection				   Mutex;
	TArray<TUniquePtr<IBatchInferenceContext>> Contexts;
	TMap<int64, TUniquePtr<FRequest>>		   Requests;
	UE::Tasks::FTaskConcurrencyLimiter		   Tasks;
	FNPCBackgroundStats						   Stats;
	// Bound task and handle overhead even for one-float submissions, including fills in progress.
	static constexpr int32 MaxPendingRequests = 4096;
	int32				   PendingRequests = 0;
	bool				   bStopping = false;
};

TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> FNPCBackgroundScheduler::Create(const FNPCBackgroundSchedulerSettings& Settings,
	const TSharedRef<IBatchInferenceBackend>& Backend, FString* OutError)
{
	const auto Fail = [OutError](const TCHAR* Message) {
		if (OutError)
		{
			*OutError = Message;
		}
		return nullptr;
	};
	const int32 ObsSize = Backend->GetObservationSize();
	const int32 ActSize = Backend->GetActionSize();
	if (Settings.WorkerCount < 1 || Settings.WorkerCount > FNPCBackgroundSchedulerSettings::MaxWorkersPerBucket || Settings.MaxBatchSize < 1 || Settings.MaxPendingRows < 1
		|| Settings.MaxPendingBytes < 1 || !FMath::IsFinite(Settings.DefaultMaxAgeMs) || Settings.DefaultMaxAgeMs < 0
		|| ObsSize < 1 || ActSize < 1 || int64(Settings.MaxPendingRows) * FMath::Max(ObsSize, ActSize) > MAX_int32)
	{
		return Fail(TEXT("Invalid background inference settings or tensor sizes"));
	}
	FNPCBackgroundSchedulerSettings Effective = Settings;
	// Every row in this bucket has the same tensor footprint, so the effective row cap also bounds bytes.
	const int64 BytesPerRow = (int64(ObsSize) + ActSize) * sizeof(float);
	Effective.MaxPendingRows = int32(FMath::Min(int64(Settings.MaxPendingRows), Settings.MaxPendingBytes / BytesPerRow));
	if (Effective.MaxPendingRows == 0)
	{
		return Fail(TEXT("The request byte limit cannot hold one row"));
	}
	auto Impl = MakeShared<FNPCBackgroundSchedulerImpl, ESPMode::ThreadSafe>(Effective, ObsSize, ActSize, Backend);
	if (!Impl->Budget.Reserve(Effective.MaxPendingBytes, Effective.WorkerCount))
	{
		return Fail(TEXT("The process background inference budget is exhausted"));
	}
	for (int32 Index = 0; Index < Settings.WorkerCount; ++Index)
	{
		auto Context = Backend->CreateContext();
		if (!Context)
		{
			return Fail(TEXT("Could not create a background inference context"));
		}
		Impl->Contexts.Add(MoveTemp(Context));
	}
	if (OutError)
	{
		OutError->Reset();
	}
	return MakeShareable(new FNPCBackgroundScheduler(MoveTemp(Impl)));
}

FNPCBackgroundScheduler::FNPCBackgroundScheduler(TSharedRef<FNPCBackgroundSchedulerImpl, ESPMode::ThreadSafe> InImpl)
	: Impl(MoveTemp(InImpl))
{
}

FNPCBackgroundScheduler::~FNPCBackgroundScheduler()
{
	Close();
}

ENPCBackgroundStatus FNPCBackgroundScheduler::Submit(TConstArrayView<float> Observations, const FNPCBackgroundSubmitOptions& Options,
	FNPCBackgroundRequest& OutRequest)
{
	const int32 Rows = Observations.Num() % Impl->ObsSize == 0 ? Observations.Num() / Impl->ObsSize : 0;
	return SubmitWith(Rows, [Observations](TArrayView<float> Buffer) { FMemory::Memcpy(Buffer.GetData(), Observations.GetData(), Observations.Num() * sizeof(float)); }, Options, OutRequest);
}

ENPCBackgroundStatus FNPCBackgroundScheduler::SubmitWith(int32 Rows, TFunctionRef<void(TArrayView<float>)> Fill,
	const FNPCBackgroundSubmitOptions& Options, FNPCBackgroundRequest& OutRequest)
{
	OutRequest = {};
	const double Now = FPlatformTime::Seconds();
	const double ObservedAt = Options.ObservedAt.Get(Now);
	const float	 AgeMs = Options.MaxAgeMs < 0 ? Impl->Settings.DefaultMaxAgeMs : Options.MaxAgeMs;
	const double Deadline = AgeMs > 0 ? ObservedAt + AgeMs * .001 : 0;
	{
		FScopeLock Lock(&Impl->Mutex);
		if (Rows <= 0 || Rows > Impl->Settings.MaxPendingRows || !FMath::IsFinite(Options.MaxAgeMs) || !FMath::IsFinite(ObservedAt))
		{
			++Impl->Stats.InvalidSubmissions;
			return ENPCBackgroundStatus::Invalid;
		}
		if (Impl->bStopping || Impl->PendingRequests >= Impl->MaxPendingRequests || Rows > Impl->Settings.MaxPendingRows - Impl->Stats.PendingRows)
		{
			++Impl->Stats.BusyRejections;
			return ENPCBackgroundStatus::Busy;
		}
		if (ObservedAt > Now || (AgeMs > 0 && Now >= Deadline))
		{
			return ENPCBackgroundStatus::Expired;
		}
		++Impl->PendingRequests;
		Impl->Stats.PendingRows += Rows;
	}

	auto Request = MakeUnique<FNPCBackgroundSchedulerImpl::FRequest>();
	Request->Rows = Rows;
	Request->UserTag = Options.UserTag;
	Request->Input.Init(std::numeric_limits<float>::quiet_NaN(), Rows * Impl->ObsSize);
	Request->Output.SetNumUninitialized(Rows * Impl->ActSize);
	Fill(Request->Input);
	const bool bFinite = Algo::AllOf(Request->Input, [](float Value) { return FMath::IsFinite(Value); });

	FScopeLock Lock(&Impl->Mutex);
	Request->ObservedAt = ObservedAt;
	Request->Deadline = Deadline;
	Impl->Expire(*Request);
	if (!bFinite || Impl->bStopping || Request->Status == ENPCBackgroundStatus::Expired)
	{
		--Impl->PendingRequests;
		Impl->Stats.PendingRows -= Rows;
		Impl->Stats.InvalidSubmissions += !bFinite;
		Impl->Stats.BusyRejections += bFinite && Impl->bStopping;
		return !bFinite ? ENPCBackgroundStatus::Invalid : Impl->bStopping ? ENPCBackgroundStatus::Busy
																		  : ENPCBackgroundStatus::Expired;
	}
	do
	{
		Request->Id = NextRequestId.fetch_add(1, std::memory_order_relaxed);
	}
	while (Request->Id == 0);
	OutRequest.Id = Request->Id;
	Impl->Launch(*Impl->Requests.Add(OutRequest.Id, MoveTemp(Request)));
	Impl->Stats.AcceptedRows += Rows;
	return ENPCBackgroundStatus::Pending;
}

ENPCBackgroundStatus FNPCBackgroundScheduler::GetStatus(FNPCBackgroundRequest Handle) const
{
	FScopeLock	Lock(&Impl->Mutex);
	const auto* Request = Impl->Requests.Find(Handle.Id);
	if (!Request || (*Request)->bDiscard)
	{
		return ENPCBackgroundStatus::Invalid;
	}
	return (*Request)->JobsRemaining != 0
		? ENPCBackgroundStatus::Pending
		: (*Request)->Status;
}

ENPCBackgroundStatus FNPCBackgroundScheduler::Consume(FNPCBackgroundRequest Handle, FNPCBackgroundResult& OutResult)
{
	FScopeLock Lock(&Impl->Mutex);
	auto*	   Value = Impl->Requests.Find(Handle.Id);
	if (!Value || (*Value)->bDiscard)
	{
		return ENPCBackgroundStatus::Invalid;
	}
	auto& Request = **Value;
	// A failing/expired request may still have workers writing to its buffers.
	if (Request.JobsRemaining != 0)
	{
		return ENPCBackgroundStatus::Pending;
	}
	const ENPCBackgroundStatus Status = Request.Status;
	OutResult = {};
	OutResult.UserTag = Request.UserTag;
	if (Status == ENPCBackgroundStatus::Completed)
	{
		OutResult.ActionSize = Impl->ActSize;
		OutResult.Actions = MoveTemp(Request.Output);
	}
	Impl->Retire(Request);
	return Status;
}

bool FNPCBackgroundScheduler::Cancel(FNPCBackgroundRequest Handle)
{
	FScopeLock Lock(&Impl->Mutex);
	auto*	   Request = Impl->Requests.Find(Handle.Id);
	if (!Request || (*Request)->bDiscard)
	{
		return false;
	}
	(*Request)->bDiscard = true;
	Impl->Finish(**Request);
	return true;
}

void FNPCBackgroundScheduler::Close()
{
	FScopeLock Lock(&Impl->Mutex);
	Impl->bStopping = true;
	for (auto It = Impl->Requests.CreateIterator(); It; ++It)
	{
		auto& Request = *It.Value();
		Request.bDiscard = true;
		if (Request.JobsRemaining == 0)
		{
			Impl->Stats.PendingRows -= Request.Rows;
			--Impl->PendingRequests;
			It.RemoveCurrent();
		}
	}
}

void FNPCBackgroundScheduler::Shutdown()
{
	Close();
	// Close prevents new pushes, so the limiter's one-shot wait is sufficient.
	Impl->Tasks.Wait();
}

bool FNPCBackgroundScheduler::IsShuttingDown() const
{
	FScopeLock Lock(&Impl->Mutex);
	return Impl->bStopping;
}

FNPCBackgroundStats FNPCBackgroundScheduler::GetStats() const
{
	FScopeLock Lock(&Impl->Mutex);
	return Impl->Stats;
}

int32 FNPCBackgroundScheduler::GetObservationSize() const
{
	return Impl->ObsSize;
}
int32 FNPCBackgroundScheduler::GetActionSize() const
{
	return Impl->ActSize;
}
const FNPCBackgroundSchedulerSettings& FNPCBackgroundScheduler::GetSettings() const
{
	return Impl->Settings;
}
