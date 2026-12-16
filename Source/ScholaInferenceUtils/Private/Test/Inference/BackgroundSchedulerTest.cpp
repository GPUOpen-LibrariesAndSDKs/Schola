// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#if WITH_DEV_AUTOMATION_TESTS
	#include "Inference/BackgroundInferenceScheduler.h"
	#include "Test/Inference/DeterministicBatchBackend.h"
	#include "Inference/ScholaInferenceSettings.h"
	#include "Misc/AutomationTest.h"
	#include "Misc/ScopeExit.h"
	#include "Math/RandomStream.h"
	#include "Async/Async.h"
	#include "Async/ParallelFor.h"
	#include "HAL/Event.h"
	#include <limits>

namespace
{
	FDeterministicBatchBackendSettings MakeSettings()
	{
		FDeterministicBatchBackendSettings Settings;
		Settings.ObservationSize = Settings.ActionSize = 1;
		return Settings;
	}

	ENPCBackgroundStatus Poll(FNPCBackgroundScheduler& Scheduler, FNPCBackgroundRequest Request, FNPCBackgroundResult& Result)
	{
		const double		 Deadline = FPlatformTime::Seconds() + 5;
		ENPCBackgroundStatus Status;
		do
		{
			Status = Scheduler.Consume(Request, Result);
			if (Status == ENPCBackgroundStatus::Pending)
			{
				FPlatformProcess::SleepNoStats(.001f);
			}
		}
		while (Status == ENPCBackgroundStatus::Pending && FPlatformTime::Seconds() < Deadline);
		return Status;
	}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundBackpressureTest, "Schola.Inference.Background.Scheduler.Backpressure",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundBackpressureTest::RunTest(const FString&)
{
	auto							Backend = MakeShared<FDeterministicBatchBackend>(MakeSettings());
	FNPCBackgroundSchedulerSettings Settings;
	Settings.WorkerCount = 2;
	Settings.MaxPendingRows = 4;
	Settings.MaxBatchSize = 2;
	auto Scheduler = FNPCBackgroundScheduler::Create(Settings, Backend);
	Backend->SetGateOpen(false);
	ON_SCOPE_EXIT
	{
		Backend->SetGateOpen(true);
	};

	const float			  Input[] = { 1, 2, 3, 4 };
	FNPCBackgroundRequest First, Other;
	TestEqual(TEXT("Accept the full queue"), Scheduler->Submit(Input, {}, First), ENPCBackgroundStatus::Pending);
	TestTrue(TEXT("Two engine jobs use separate contexts"), Backend->WaitForBlockedCalls(2));
	constexpr int32	   Producers = 16, Attempts = 1024;
	std::atomic<int32> Unexpected{ 0 };
	ParallelFor(Producers, [&](int32 Producer) {
		FRandomStream Random(0x7c91 + Producer);
		for (int32 I = 0; I < Attempts; ++I)
		{
			FNPCBackgroundRequest		Rejected;
			FNPCBackgroundSubmitOptions Options;
			const bool					bInvalid = I % 2 == 0;
			if (bInvalid && I % 4 == 0)
			{
				Options.MaxAgeMs = std::numeric_limits<float>::quiet_NaN();
			}
			const int32 Rows = bInvalid && I % 4 == 2 ? Random.RandRange(5, 65536) : Random.RandRange(1, 4);
			const auto	Status = Scheduler->SubmitWith(Rows, [&](auto) { ++Unexpected; }, Options, Rejected);
			if (Rejected.IsSet() || Status != (bInvalid ? ENPCBackgroundStatus::Invalid : ENPCBackgroundStatus::Busy))
			{
				++Unexpected;
			}
		}
	});
	TestEqual(TEXT("All concurrent rejections have the expected status, no handle, and no fill"), Unexpected.load(), 0);
	const auto Pressure = Scheduler->GetStats();
	TestEqual(TEXT("Busy rejections counted exactly"), Pressure.BusyRejections, int64(Producers * Attempts / 2));
	TestEqual(TEXT("Invalid submissions counted exactly"), Pressure.InvalidSubmissions, int64(Producers * Attempts / 2));
	TestTrue(TEXT("Discard outstanding request"), Scheduler->Cancel(First));
	TestEqual(TEXT("Running batches still hold capacity"), Scheduler->GetStats().PendingRows, 4);

	Backend->SetGateOpen(true);
	const double Deadline = FPlatformTime::Seconds() + 5;
	while (Scheduler->GetStats().PendingRows > 0 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.001f);
	}
	TestEqual(TEXT("Cancelled work frees capacity after execution"), Scheduler->GetStats().PendingRows, 0);
	TestEqual(TEXT("Cancelled handle is retired"), Scheduler->GetStatus(First), ENPCBackgroundStatus::Invalid);
	TestEqual(TEXT("Accept again"), Scheduler->Submit(Input, {}, Other), ENPCBackgroundStatus::Pending);
	FNPCBackgroundResult Result;
	TestEqual(TEXT("Consume exactly once"), Poll(*Scheduler, Other, Result), ENPCBackgroundStatus::Completed);
	TestTrue(TEXT("Parallel batches preserve row order"), Result.Actions == TArray<float>{ 2, 4, 6, 8 });
	TestEqual(TEXT("Consumed handle is retired"), Scheduler->Consume(Other, Result), ENPCBackgroundStatus::Invalid);
	TestFalse(TEXT("A context is never used concurrently"), Backend->HadConcurrentContextUse());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundProcessBudgetTest, "Schola.Inference.Background.Scheduler.ProcessBudget",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundProcessBudgetTest::RunTest(const FString&)
{
	const auto						Backend = MakeShared<FDeterministicBatchBackend>(MakeSettings());
	FNPCBackgroundSchedulerSettings Settings;
	const auto*						Project = GetDefault<UScholaInferenceSettings>();
	const int64						Limit = int64(Project->MaxProcessTensorMiB) * 1024 * 1024;
	Settings.WorkerCount = 1;
	Settings.MaxPendingBytes = Limit + 1;
	TestFalse(TEXT("Reject a request above the configured process budget"), FNPCBackgroundScheduler::Create(Settings, Backend).IsValid());
	Settings.MaxPendingBytes = Limit;
	auto First = FNPCBackgroundScheduler::Create(Settings, Backend);
	TestTrue(TEXT("Reserve the configured budget without allocating tensors"), First.IsValid());
	Settings.MaxPendingBytes = Limit / 2;
	TestFalse(TEXT("The aggregate budget rejects a second reservation"), FNPCBackgroundScheduler::Create(Settings, Backend).IsValid());
	First.Reset();
	TestTrue(TEXT("Destroying the scheduler returns its reservation"), FNPCBackgroundScheduler::Create(Settings, Backend).IsValid());
	if (Project->MaxProcessWorkerContexts <= FNPCBackgroundSchedulerSettings::MaxWorkersPerBucket)
	{
		Settings.WorkerCount = Project->MaxProcessWorkerContexts;
		auto AllContexts = FNPCBackgroundScheduler::Create(Settings, Backend);
		TestTrue(TEXT("Reserve all configured worker contexts"), AllContexts.IsValid());
		Settings.WorkerCount = 1;
		TestFalse(TEXT("The aggregate context cap rejects another scheduler"), FNPCBackgroundScheduler::Create(Settings, Backend).IsValid());
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundFailureTest, "Schola.Inference.Background.Scheduler.Failure",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundFailureTest::RunTest(const FString&)
{
	auto Config = MakeSettings();
	Config.bFail = true;
	auto				  Scheduler = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), MakeShared<FDeterministicBatchBackend>(Config));
	const float			  Input[] = { 7 };
	FNPCBackgroundRequest Request;
	TestEqual(TEXT("Accept the work"), Scheduler->Submit(Input, {}, Request), ENPCBackgroundStatus::Pending);
	FNPCBackgroundResult Result;
	TestEqual(TEXT("Backend failure is terminal"), Poll(*Scheduler, Request, Result), ENPCBackgroundStatus::Failed);
	TestTrue(TEXT("Failure returns no actions"), Result.Actions.IsEmpty());
	TestEqual(TEXT("Failure frees capacity"), Scheduler->GetStats().PendingRows, 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundCapacityTest, "Schola.Inference.Background.Scheduler.RequestCapacity",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundCapacityTest::RunTest(const FString&)
{
	FNPCBackgroundSchedulerSettings Settings;
	Settings.WorkerCount = Settings.MaxBatchSize = 1;
	Settings.MaxPendingRows = 8192;
	auto				  Scheduler = FNPCBackgroundScheduler::Create(Settings, MakeShared<FDeterministicBatchBackend>(MakeSettings()));
	const float			  Mixed[] = { 1, std::numeric_limits<float>::max() };
	FNPCBackgroundRequest Request, First;
	FNPCBackgroundResult  Result;
	Scheduler->Submit(Mixed, {}, Request);
	TestEqual(TEXT("Overflow in second slice fails both"), Poll(*Scheduler, Request, Result), ENPCBackgroundStatus::Failed);
	TestTrue(TEXT("No partial actions"), Result.Actions.IsEmpty());

	const float Input[] = { 1 };
	for (int32 I = 0; I < 4096; ++I)
	{
		if (Scheduler->Submit(Input, {}, I ? Request : First) != ENPCBackgroundStatus::Pending)
		{
			AddError(TEXT("Early rejection"));
			return false;
		}
	}
	TestEqual(TEXT("Tiny requests hit metadata cap"), Scheduler->Submit(Input, {}, Request), ENPCBackgroundStatus::Busy);
	TestEqual(TEXT("Consume first"), Poll(*Scheduler, First, Result), ENPCBackgroundStatus::Completed);
	TestEqual(TEXT("Capacity restored"), Scheduler->Submit(Input, {}, Request), ENPCBackgroundStatus::Pending);
	Scheduler->Shutdown();
	TestEqual(TEXT("All rows retired"), Scheduler->GetStats().PendingRows, 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundExpiryTest, "Schola.Inference.Background.Scheduler.Expiry",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundExpiryTest::RunTest(const FString&)
{
	auto Backend = MakeShared<FDeterministicBatchBackend>(MakeSettings());
	auto Scheduler = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), Backend);
	Backend->SetGateOpen(false);
	ON_SCOPE_EXIT
	{
		Backend->SetGateOpen(true);
	};
	const float					Input[] = { 5 };
	FNPCBackgroundSubmitOptions Options;
	Options.MaxAgeMs = 1;
	FNPCBackgroundRequest Request;
	TestEqual(TEXT("Accept the request"), Scheduler->Submit(Input, Options, Request), ENPCBackgroundStatus::Pending);
	FPlatformProcess::SleepNoStats(.01f);
	Backend->SetGateOpen(true);
	FNPCBackgroundResult Result;
	TestEqual(TEXT("Expired work cannot deliver actions"), Poll(*Scheduler, Request, Result), ENPCBackgroundStatus::Expired);
	TestTrue(TEXT("No result after deadline"), Result.Actions.IsEmpty());

	int32 Fills = 0;
	Options.ObservedAt = FPlatformTime::Seconds() - 1;
	TestEqual(TEXT("The observation deadline includes gather"), Scheduler->SubmitWith(1, [&](auto) { ++Fills; }, Options, Request), ENPCBackgroundStatus::Expired);
	Options.ObservedAt = FPlatformTime::Seconds() + 1;
	TestEqual(TEXT("A backwards clock cannot revive a future sample"), Scheduler->SubmitWith(1, [&](auto) { ++Fills; }, Options, Request), ENPCBackgroundStatus::Expired);
	Options.ObservedAt = -1.0;
	TestEqual(TEXT("A negative deadline still expires"), Scheduler->SubmitWith(1, [&](auto) { ++Fills; }, Options, Request), ENPCBackgroundStatus::Expired);
	TestEqual(TEXT("No expired submission invokes gather"), Fills, 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundBoundaryFuzzTest, "Schola.Inference.Background.Scheduler.BoundaryFuzz",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundBoundaryFuzzTest::RunTest(const FString&)
{
	auto Config = MakeSettings();
	Config.ObservationSize = 2;
	auto								  Backend = MakeShared<FDeterministicBatchBackend>(Config);
	const FNPCBackgroundSchedulerSettings Defaults;
	const float							  NaN = std::numeric_limits<float>::quiet_NaN();
	const float							  Infinity = std::numeric_limits<float>::infinity();
	const auto							  Reject = [&](auto Field, auto Value) {
		auto Invalid = Defaults;
		Invalid.*Field = Value;
		FString Error;
		TestFalse(TEXT("Invalid scheduler config rejected"), FNPCBackgroundScheduler::Create(Invalid, Backend, &Error).IsValid());
		TestFalse(TEXT("Rejection contains an error"), Error.IsEmpty());
	};
	using FSettings = FNPCBackgroundSchedulerSettings;
	Reject(&FSettings::WorkerCount, 0);
	Reject(&FSettings::WorkerCount, -1);
	Reject(&FSettings::WorkerCount, MAX_int32);
	Reject(&FSettings::MaxBatchSize, MIN_int32);
	Reject(&FSettings::MaxPendingRows, MAX_int32);
	Reject(&FSettings::MaxPendingRows, 0);
	Reject(&FSettings::MaxPendingBytes, 0);
	Reject(&FSettings::MaxPendingBytes, 11);
	Reject(&FSettings::DefaultMaxAgeMs, NaN);

	auto Settings = Defaults;
	Settings.MaxPendingRows = 32;
	Settings.MaxBatchSize = 7;
	auto Scheduler = FNPCBackgroundScheduler::Create(Settings, Backend);
	auto Foreign = FNPCBackgroundScheduler::Create(Settings, Backend);
	// Cover single rows, both sides of a batch boundary and the full queue.
	const int32 RowCounts[] = { 1, 6, 7, 8, 31, 32 };
	for (int32 Iteration = 0; Iteration < UE_ARRAY_COUNT(RowCounts); ++Iteration)
	{
		const int32	  Rows = RowCounts[Iteration];
		const float	  Value = -13.f;
		TArray<float> Input;
		Input.Init(Value, Rows * 2);
		FNPCBackgroundRequest		Bad{ MAX_int64 };
		FNPCBackgroundSubmitOptions Options;
		ENPCBackgroundStatus		Status;
		switch (Iteration)
		{
			case 0:
				Input.Pop();
				Status = Scheduler->Submit(Input, Options, Bad);
				break;
			case 1:
				Input.Last() = NaN;
				Status = Scheduler->Submit(Input, Options, Bad);
				break;
			case 2:
				Input.Last() = -Infinity;
				Status = Scheduler->Submit(Input, Options, Bad);
				break;
			case 3:
				Options.MaxAgeMs = Infinity;
				Status = Scheduler->Submit(Input, Options, Bad);
				break;
			case 4:
				Status = Scheduler->SubmitWith(Rows, [Value](TArrayView<float> Buffer) { Buffer[0] = Value; }, Options, Bad);
				break;
			default:
				Status = Scheduler->SubmitWith(MAX_int32, [](TArrayView<float>) {}, Options, Bad);
				break;
		}
		TestEqual(TEXT("Malformed input rejected before execution"), Status, ENPCBackgroundStatus::Invalid);
		TestFalse(TEXT("Rejected input returns no handle"), Bad.IsSet());
		TestEqual(TEXT("Rejection rolls back its capacity"), Scheduler->GetStats().PendingRows, 0);

		Input.Init(Value, Rows * 2);
		FNPCBackgroundRequest Local, ForeignHandle;
		FNPCBackgroundResult  Result;
		if (!TestEqual(TEXT("Accept valid input after rejection"), Scheduler->Submit(Input, {}, Local), ENPCBackgroundStatus::Pending)
			|| !TestEqual(TEXT("Accept work on another scheduler"), Foreign->Submit(Input, {}, ForeignHandle), ENPCBackgroundStatus::Pending))
		{
			return false;
		}
		TestFalse(TEXT("Foreign handle cannot cancel current request"), Scheduler->Cancel(ForeignHandle));
		TestEqual(TEXT("Foreign handle cannot consume current request"), Scheduler->Consume(ForeignHandle, Result), ENPCBackgroundStatus::Invalid);
		if (!TestEqual(TEXT("Consume the valid request"), Poll(*Scheduler, Local, Result), ENPCBackgroundStatus::Completed))
		{
			return false;
		}
		TArray<float> Expected;
		Expected.Init(Value * 2, Rows);
		TestTrue(TEXT("All outputs match the reference"), Result.Actions == Expected);
		TestEqual(TEXT("Consume the independent request"), Poll(*Foreign, ForeignHandle, Result), ENPCBackgroundStatus::Completed);
		TestEqual(TEXT("Consumed handle cannot be reused"), Scheduler->GetStatus(Local), ENPCBackgroundStatus::Invalid);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundShutdownAdmissionTest, "Schola.Inference.Background.Scheduler.ShutdownDuringFill",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundShutdownAdmissionTest::RunTest(const FString&)
{
	auto	   Scheduler = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), MakeShared<FDeterministicBatchBackend>(MakeSettings()));
	FEventRef  Filling;
	FEventRef  Continue;
	auto	   Submission = Async(EAsyncExecution::ThreadPool, [&] {
		FNPCBackgroundRequest Request;
		return Scheduler->SubmitWith(1, [&](TArrayView<float> Input) {
            Filling->Trigger();
            Continue->Wait();
            Input[0] = 3; }, {}, Request);
	});
	const bool bReachedFill = Filling->Wait(5000);
	if (bReachedFill)
	{
		Scheduler->Shutdown();
	}
	Continue->Trigger();
	TestTrue(TEXT("Submission entered its fill callback"), bReachedFill);
	TestEqual(TEXT("Shutdown prevents dispatch after the fill returns"), Submission.Get(), ENPCBackgroundStatus::Busy);
	TestEqual(TEXT("Shutdown leaves no reserved rows"), Scheduler->GetStats().PendingRows, 0);
	Scheduler->Shutdown();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBackgroundInFlightShutdownTest, "Schola.Inference.Background.Scheduler.ShutdownDuringInference",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FBackgroundInFlightShutdownTest::RunTest(const FString&)
{
	auto							Backend = MakeShared<FDeterministicBatchBackend>(MakeSettings());
	FNPCBackgroundSchedulerSettings Settings;
	Settings.WorkerCount = 1;
	auto Scheduler = FNPCBackgroundScheduler::Create(Settings, Backend);
	Backend->SetGateOpen(false);
	const float			  Input[] = { 7 };
	FNPCBackgroundRequest Request;
	TestEqual(TEXT("Accept request before teardown"), Scheduler->Submit(Input, {}, Request), ENPCBackgroundStatus::Pending);
	if (!TestTrue(TEXT("Backend call has started"), Backend->WaitForBlockedCalls(1)))
	{
		Backend->SetGateOpen(true);
		return false;
	}

	FNPCBackgroundRequest Queued;
	TestEqual(TEXT("Accept a second request in the native pool queue"), Scheduler->Submit(Input, {}, Queued), ENPCBackgroundStatus::Pending);
	Scheduler->Close();
	TestEqual(TEXT("Close invalidates the handle while the backend remains blocked"), Scheduler->GetStatus(Request), ENPCBackgroundStatus::Invalid);

	auto		 Shutdown = Async(EAsyncExecution::Thread, [&] { Scheduler->Shutdown(); });
	const double Deadline = FPlatformTime::Seconds() + 5;
	while (!Scheduler->IsShuttingDown() && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.001f);
	}
	TestTrue(TEXT("Teardown waits for the active call"), Scheduler->IsShuttingDown() && !Shutdown.IsReady());
	FNPCBackgroundRequest Late;
	TestEqual(TEXT("Teardown rejects new requests"), Scheduler->Submit(Input, {}, Late), ENPCBackgroundStatus::Busy);
	Backend->SetGateOpen(true);
	Shutdown.Wait();
	TestEqual(TEXT("Active request bytes retired after teardown"), Scheduler->GetStats().PendingRows, 0);
	TestEqual(TEXT("Queued work was discarded before calling the model"), Scheduler->GetStats().BackendCalls, int64(1));
	TestEqual(TEXT("Queued handle is invalid after teardown"), Scheduler->GetStatus(Queued), ENPCBackgroundStatus::Invalid);
	TestEqual(TEXT("Old request invalid after teardown"), Scheduler->GetStatus(Request), ENPCBackgroundStatus::Invalid);
	return true;
}
#endif
