// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#if WITH_DEV_AUTOMATION_TESTS && WITH_EDITOR
	#include "ScholaMassBridgeTestTypes.h"
	#include "MassEntitySubsystem.h"
	#include "Math/RandomStream.h"
	#include "Misc/AutomationTest.h"
	#include "NNEModelData.h"
	#include <limits>

namespace
{
	// ONNX opset 13: action = Add(obs, obs), dynamic shape [batch, 1].
	// clang-format off
	static constexpr uint8 DoubleModel[] = {
		0x08, 0x08, 0x3a, 0x5c, 0x0a, 0x17, 0x0a, 0x03, 0x6f, 0x62, 0x73, 0x0a,
		0x03, 0x6f, 0x62, 0x73, 0x12, 0x06, 0x61, 0x63, 0x74, 0x69, 0x6f, 0x6e,
		0x22, 0x03, 0x41, 0x64, 0x64, 0x12, 0x06, 0x64, 0x6f, 0x75, 0x62, 0x6c,
		0x65, 0x5a, 0x1a, 0x0a, 0x03, 0x6f, 0x62, 0x73, 0x12, 0x13, 0x0a, 0x11,
		0x08, 0x01, 0x12, 0x0d, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63,
		0x68, 0x0a, 0x02, 0x08, 0x01, 0x62, 0x1d, 0x0a, 0x06, 0x61, 0x63, 0x74,
		0x69, 0x6f, 0x6e, 0x12, 0x13, 0x0a, 0x11, 0x08, 0x01, 0x12, 0x0d, 0x0a,
		0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x02, 0x08, 0x01,
		0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d,
	};
	// clang-format on

	struct FNNEMassFixture
	{
		UWorld*						   World = UWorld::CreateWorld(EWorldType::Game, false);
		UScholaMassInferenceSubsystem& Service = *World->GetSubsystem<UScholaMassInferenceSubsystem>();
		FMassEntityManager&			   Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
		FScholaMassInferenceBridge&	   Bridge = FScholaMassTestAccess::Bridge(Service);

		~FNNEMassFixture() { World->DestroyWorld(false); }

		FScholaMassPolicy CreatePolicy(int32 Workers, int32 PendingRows, FString& Error)
		{
			FScholaMassPolicyConfig Config;
			Config.Model = NewObject<UNNEModelData>(World);
			Config.Model->Init(TEXT("onnx"), MakeArrayView(DoubleModel));
			Config.WorkerCount = Workers;
			Config.MaxBatchSize = 17;
			Config.MaxPendingRows = PendingRows;
			Config.MaxActionAgeMs = 0;
			return Service.CreatePolicy(Config, Error);
		}

		ENPCBackgroundStatus Submit(const FScholaMassPolicy& Policy, TConstArrayView<FMassEntityHandle> Entities, float FirstObservation)
		{
			return Bridge.Submit(Policy.GetBucketId(), Manager, Entities, [FirstObservation](TArrayView<float> Rows) {
                for (int32 I = 0; I < Rows.Num(); ++I)
                {
                    Rows[I] = FirstObservation + I;
                } }, FPlatformTime::Seconds());
		}

		bool WaitForNNE(const FScholaMassPolicy& Policy)
		{
			const auto	 Scheduler = Bridge.GetScheduler(Policy.GetBucketId());
			const int64	 Expected = Scheduler->GetStats().AcceptedRows;
			const double Deadline = FPlatformTime::Seconds() + 10;
			while (Scheduler->GetStats().CompletedRows < Expected && FPlatformTime::Seconds() < Deadline)
			{
				FPlatformProcess::SleepNoStats(.001f);
			}
			return Scheduler->GetStats().CompletedRows == Expected;
		}

		bool WaitForTerminalRows(const FScholaMassPolicy& Policy)
		{
			const auto	 Scheduler = Bridge.GetScheduler(Policy.GetBucketId());
			const double Deadline = FPlatformTime::Seconds() + 10;
			for (;;)
			{
				const auto Stats = Scheduler->GetStats();
				if (Stats.CompletedRows + Stats.FailedRows + Stats.ExpiredRows == Stats.AcceptedRows)
				{
					return true;
				}
				if (FPlatformTime::Seconds() >= Deadline)
				{
					return false;
				}
				FPlatformProcess::SleepNoStats(.001f);
			}
		}

		TConstArrayView<float> HeldAction(FMassEntityHandle Entity) const
		{
			return Bridge.GetHeldAction(Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity));
		}
	};
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNEQueuePressureTest, "Schola.Mass.NNE.QueuePressure",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNEQueuePressureTest::RunTest(const FString&)
{
	constexpr int32 Capacity = 32768, Waves = 4, Attempts = 4096;
	FNNEMassFixture Fixture;
	FString			Error;
	const auto		Policy = Fixture.CreatePolicy(8, Capacity, Error);
	if (!TestTrue(TEXT("Create NNE policy: ") + Error, Policy.IsValid()))
	{
		return false;
	}
	const int32				  Id = Policy.GetBucketId();
	TArray<FMassEntityHandle> Crowd, Ready;
	Policy.BatchCreateEntities(Fixture.Manager, {}, Waves * Capacity, Crowd, [](const FMassEntityView&, int32) {});
	if (!TestEqual(TEXT("Bind a crowd at the world limit"), Crowd.Num(), Waves * Capacity))
	{
		return false;
	}

	TestFalse(TEXT("A binding beyond the world limit is rejected"), Fixture.Bridge.CanBind(Id, 1));
	FRandomStream Random(0xB91A);
	for (int32 Wave = 0; Wave < Waves; ++Wave)
	{
		const auto Rows = MakeArrayView(Crowd).Slice(Wave * Capacity, Capacity);
		const auto Reserve = Fixture.Bridge.Submit(Id, Fixture.Manager, Rows, [&](TArrayView<float> Values) {
			for (int32 I = 0; I < Values.Num(); ++I)
			{
				Values[I] = float(I);
			} }, FPlatformTime::Seconds());
		if (!TestEqual(TEXT("Fill the queue after the previous wave drains"), Reserve, ENPCBackgroundStatus::Pending))
		{
			return false;
		}
		int32	   Fills = 0;
		const auto Probe = [&](TConstArrayView<FMassEntityHandle> Entities) {
			return Fixture.Bridge.Submit(Id, Fixture.Manager, Entities, [&](TArrayView<float>) { ++Fills; }, FPlatformTime::Seconds());
		};
		for (int32 Attempt = 0; Attempt < Attempts; ++Attempt)
		{
			const auto				Entity = Rows[Random.RandRange(0, Capacity - 1)];
			const FMassEntityHandle Bad[] = { Entity, Attempt % 4 == 0 ? Entity : FMassEntityHandle() };
			const bool				bInvalid = Attempt % 2 == 0;
			const auto				Status = bInvalid ? Probe(Bad) : Probe(MakeArrayView(&Entity, 1));
			if (Status != (bInvalid ? ENPCBackgroundStatus::Invalid : ENPCBackgroundStatus::Busy))
			{
				AddError(FString::Printf(TEXT("Unexpected rejection at wave %d, attempt %d"), Wave, Attempt));
				return false;
			}
		}
		if (!TestTrue(TEXT("Pressure never invokes gather and NNE finishes the admitted rows"), Fills == 0 && Fixture.WaitForNNE(Policy)))
		{
			return false;
		}
		TestEqual(TEXT("Unconsumed output still occupies capacity"), Probe(Rows.Left(1)), ENPCBackgroundStatus::Busy);
		Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
		TestEqual(TEXT("All admitted rows survive load"), Ready.Num(), Capacity);
		for (int32 I = 0; I < Rows.Num(); ++I)
		{
			const auto Action = Fixture.HeldAction(Rows[I]);
			if (Action.Num() != 1 || Action[0] != 2 * I)
			{
				AddError(FString::Printf(TEXT("Incorrect NNE result at wave %d, row %d"), Wave, I));
				return false;
			}
			Fixture.Bridge.MarkDelivered(Fixture.Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Rows[I]));
		}
		TestEqual(TEXT("Drain returns all reservation capacity"), Policy.GetStats().Scheduler.PendingRows, 0);

		TArray<uint8> Sample;
		Sample.SetNumUninitialized(Capacity);
		int32 Healthy = 0;
		for (uint8& Kind : Sample)
		{
			Kind = Random.RandRange(0, 15);
			Healthy += Kind >= 3;
		}
		const auto Mixed = Fixture.Bridge.Submit(Id, Fixture.Manager, Rows, [&](TArrayView<float> Values) {
			for (int32 I = 0; I < Values.Num(); ++I)
			{
				if (Sample[I] == 0)
				{
					continue;
				}
				Values[I] = Sample[I] == 1 ? std::numeric_limits<float>::infinity()
					: Sample[I] == 2 ? -std::numeric_limits<float>::infinity() : float(-I - 1);
			} }, FPlatformTime::Seconds());
		if (!TestTrue(TEXT("Mixed numeric tape admits only finite rows"), Mixed == ENPCBackgroundStatus::Pending && Policy.GetStats().Scheduler.PendingRows == Healthy && Fixture.WaitForNNE(Policy)))
		{
			return false;
		}
		TestEqual(TEXT("A second crowd-sized submission cannot oversubscribe the queue"), Probe(Rows), ENPCBackgroundStatus::Busy);
		Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
		TestEqual(TEXT("Only healthy rows deliver"), Ready.Num(), Healthy);
		for (int32 I = 0; I < Rows.Num(); ++I)
		{
			const auto Action = Fixture.HeldAction(Rows[I]);
			if (Action.Num() != 1 || Action[0] != (Sample[I] >= 3 ? -2 * (I + 1) : 2 * I))
			{
				AddError(FString::Printf(TEXT("Corrupt or misrouted NNE output at wave %d, row %d"), Wave, I));
				return false;
			}
			Fixture.Bridge.MarkDelivered(Fixture.Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Rows[I]));
		}
		TestEqual(TEXT("Invalid observations release all capacity after drain"), Policy.GetStats().Scheduler.PendingRows, 0);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNELifetimeFuzzTest, "Schola.Mass.NNE.SeededEntityLifetime",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNELifetimeFuzzTest::RunTest(const FString&)
{
	const auto	Initialize = [](const FMassEntityView&, int32) {};
	const int32 Seeds[] = { 17, 641, 27389, 871787 };
	for (const int32 Seed : Seeds)
	{
		FRandomStream	Random(Seed);
		FNNEMassFixture Fixture;
		FString			Error;
		const auto		Policy = Fixture.CreatePolicy(Random.RandRange(1, 8), 1024, Error);
		if (!TestTrue(TEXT("Create NNE policy: ") + Error, Policy.IsValid()))
		{
			return false;
		}
		for (int32 Round = 0; Round < 32; ++Round)
		{
			const FString				   Label = FString::Printf(TEXT("seed %d, round %d"), Seed, Round);
			const int32					   Count = Random.RandRange(1, 256);
			const float					   FirstObservation = Random.RandRange(-100000, 100000);
			TArray<FMassEntityHandle>	   Entities, Superseded, Replacements;
			TMap<FMassEntityHandle, float> Expected;
			Policy.BatchCreateEntities(Fixture.Manager, {}, Count, Entities, Initialize);
			for (int32 I = Entities.Num() - 1; I > 0; --I)
			{
				Entities.Swap(I, Random.RandRange(0, I));
			}
			if (!TestEqual(Label + TEXT(": submit the original request"), Fixture.Submit(Policy, Entities, FirstObservation), ENPCBackgroundStatus::Pending))
			{
				return false;
			}

			for (int32 I = 0; I < Entities.Num(); ++I)
			{
				const FMassEntityHandle Entity = Entities[I];
				switch (Random.RandRange(0, 4))
				{
					case 0:
						Fixture.Manager.DestroyEntity(Entity);
						Policy.BatchCreateEntities(Fixture.Manager, {}, 1, Replacements, Initialize);
						break;
					case 1:
						Policy.ReleaseSlot(Fixture.Manager, Entity);
						break;
					case 2:
						Fixture.Manager.RemoveFragmentFromEntity(Entity, FScholaInferenceScheduleFragment::StaticStruct());
						Fixture.Manager.AddFragmentToEntity(Entity, FScholaInferenceScheduleFragment::StaticStruct());
						break;
					case 3:
						Expected.Add(Entity, 2 * (200000 + Superseded.Num()));
						Superseded.Add(Entity);
						break;
					default:
						Expected.Add(Entity, 2 * (FirstObservation + I));
						break;
				}
			}
			if (!Superseded.IsEmpty() && !TestEqual(Label + TEXT(": submit newer observations"), Fixture.Submit(Policy, Superseded, 200000), ENPCBackgroundStatus::Pending))
			{
				return false;
			}
			if (!TestTrue(Label + TEXT(": finish every NNE batch"), Fixture.WaitForNNE(Policy)))
			{
				return false;
			}
			TArray<FMassEntityHandle> Ready;
			Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
			TestEqual(Label + TEXT(": only current bindings have results"), Ready.Num(), Expected.Num());
			for (const FMassEntityHandle Entity : Ready)
			{
				float	   Value;
				const auto Row = Fixture.HeldAction(Entity);
				if (!Expected.RemoveAndCopyValue(Entity, Value) || Row.Num() != 1 || Row[0] != Value)
				{
					AddError(FString::Printf(TEXT("%s: stale or incorrect result for entity %d"), *Label, Entity.Index));
					return false;
				}
			}
			Entities.RemoveAll([&](FMassEntityHandle Entity) { return !Fixture.Manager.IsEntityValid(Entity); });
			Entities.Append(Replacements);
			Fixture.Manager.BatchDestroyEntities(Entities);
			if (!TestEqual(Label + TEXT(": every slot released"), Policy.GetStats().Agents, 0))
			{
				return false;
			}
		}
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNEModelBoundaryTest, "Schola.Mass.NNE.ModelBoundary",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNEModelBoundaryTest::RunTest(const FString&)
{
	FNNEMassFixture Fixture;
	FString			Error;
	// These are scalar fields in the two TensorProto TypeProto messages of DoubleModel.
	constexpr int32 InputType = 49, OutputType = 80, InputWidth = 64, OutputWidth = 95;
	for (const uint8 Value : { uint8(2), uint8(6), uint8(7), uint8(11) })
	{
		for (const bool bChangeType : { false, true })
		{
			TArray<uint8> Data(DoubleModel, UE_ARRAY_COUNT(DoubleModel));
			Data[bChangeType ? InputType : InputWidth] = Value;
			Data[bChangeType ? OutputType : OutputWidth] = Value;
			// ONNX Add has no uint8 implementation in some ORT builds. Width 2 still tests this seed.
			if (bChangeType && Value == 2)
			{
				continue;
			}
			FScholaMassPolicyConfig Config;
			Config.Model = NewObject<UNNEModelData>(Fixture.World);
			Config.Model->Init(TEXT("onnx"), Data);
			Config.ExpectedObservationSize = Config.ExpectedActionSize = 1;
			TestFalse(TEXT("Model with wrong tensor contract is rejected"), Fixture.Service.CreatePolicy(Config, Error).IsValid());
			TestFalse(TEXT("Model failure returns a diagnostic"), Error.IsEmpty());
		}
	}
	AddExpectedError(TEXT("ONNX Runtime error|Session creation failed|Failed to create ONNX Runtime session|Failed to optimize model for CPU|Cannot create a CPU model from the model data"),
		EAutomationExpectedErrorFlags::Contains, 0);
	const int32 Truncations[] = { 1, 24, UE_ARRAY_COUNT(DoubleModel) - 1 };
	for (int32 Bytes : Truncations)
	{
		FScholaMassPolicyConfig Config;
		Config.Model = NewObject<UNNEModelData>(Fixture.World);
		Config.Model->Init(TEXT("onnx"), MakeArrayView(DoubleModel).Left(Bytes));
		TestFalse(TEXT("Truncated ONNX asset is rejected"), Fixture.Service.CreatePolicy(Config, Error).IsValid());
		TestFalse(TEXT("Parser failure returns a policy diagnostic"), Error.IsEmpty());
	}
	TestTrue(TEXT("Valid model works after rejected assets"), Fixture.CreatePolicy(2, 64, Error).IsValid());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNENumericRecoveryTest, "Schola.Mass.NNE.NumericRecovery",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNENumericRecoveryTest::RunTest(const FString&)
{
	FNNEMassFixture Fixture;
	FString			Error;
	const auto		Policy = Fixture.CreatePolicy(2, 64, Error);
	if (!TestTrue(TEXT("Create recovery policy: ") + Error, Policy.IsValid()))
	{
		return false;
	}
	TArray<FMassEntityHandle> Entities;
	Policy.BatchCreateEntities(Fixture.Manager, {}, 1, Entities, [](const FMassEntityView&, int32) {});
	TArray<FMassEntityHandle> Ready;
	for (int32 Iteration = 0; Iteration < 2; ++Iteration)
	{
		const float NonFinite = Iteration % 2 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
		TestEqual(TEXT("Reject non-finite observations"), Fixture.Submit(Policy, Entities, NonFinite), ENPCBackgroundStatus::Invalid);
		TestEqual(TEXT("Finite input can overflow inside ONNX"), Fixture.Submit(Policy, Entities, MAX_flt), ENPCBackgroundStatus::Pending);
		if (!TestTrue(TEXT("Overflow reaches a terminal state"), Fixture.WaitForTerminalRows(Policy)))
		{
			return false;
		}
		Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
		TestTrue(TEXT("Overflow result never reaches actions"), Ready.IsEmpty());
		TestEqual(TEXT("Overflow retires as a failed row"), Policy.GetStats().Scheduler.FailedRows, int64(Iteration + 1));

		const float Value = Iteration ? -5.f : 7.f;
		TestEqual(TEXT("Accept sound data after a failed model call"), Fixture.Submit(Policy, Entities, Value), ENPCBackgroundStatus::Pending);
		if (!TestTrue(TEXT("Recovery reaches a terminal state"), Fixture.WaitForTerminalRows(Policy)))
		{
			return false;
		}
		Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
		const auto Action = Fixture.HeldAction(Entities[0]);
		TestTrue(TEXT("Routed finite result matches the reference"), Ready.Num() == 1 && Action.Num() == 1 && Action[0] == Value * 2);
		Fixture.Bridge.MarkDelivered(Fixture.Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entities[0]));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNEPartialBatchTest, "Schola.Mass.NNE.PartialBatch",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNEPartialBatchTest::RunTest(const FString&)
{
	FNNEMassFixture Fixture;
	FString			Error;
	const auto		Policy = Fixture.CreatePolicy(1, 64, Error);
	if (!TestTrue(TEXT("Create policy"), Policy.IsValid()))
	{
		return false;
	}
	TArray<FMassEntityHandle> Entities, Ready;
	Policy.BatchCreateEntities(Fixture.Manager, {}, 18, Entities, [](const FMassEntityView&, int32) {});
	const int32 Id = Policy.GetBucketId();
	const auto	Submit = [&](float Tail) {
		return Fixture.Bridge.Submit(Id, Fixture.Manager, Entities, [Tail](TArrayView<float> Rows) {
			for (float& Row : Rows)
			{
				Row = 2;
			}
			Rows.Last() = Tail; }, FPlatformTime::Seconds());
	};
	TestEqual(TEXT("Accept two NNE slices"), Submit(MAX_flt), ENPCBackgroundStatus::Pending);
	if (!TestTrue(TEXT("Both slices finished"), Fixture.WaitForTerminalRows(Policy)))
	{
		return false;
	}
	const double Now = FPlatformTime::Seconds();
	Fixture.Bridge.Drain(Fixture.Manager, Now, Ready);
	TestTrue(TEXT("A failed second slice delivers no partial actions"), Ready.IsEmpty());
	TestEqual(TEXT("The worker ran both slices"), Policy.GetStats().Scheduler.BackendCalls, int64(2));
	TestEqual(TEXT("A failed bucket cools down"), Fixture.Bridge.GetGatherRows(Id, Now), 0);
	TestTrue(TEXT("Clock rollback cannot strand a bucket"), Fixture.Bridge.GetGatherRows(Id, Now - 10) > 0);
	TestTrue(TEXT("A failed bucket becomes eligible for a fresh sample"), Fixture.Bridge.GetGatherRows(Id, Now + 1) > 0);

	TestEqual(TEXT("An invalid observation does not poison healthy rows"), Submit(std::numeric_limits<float>::quiet_NaN()), ENPCBackgroundStatus::Pending);
	if (!TestTrue(TEXT("Healthy slice finished"), Fixture.WaitForTerminalRows(Policy)))
	{
		return false;
	}
	Fixture.Bridge.Drain(Fixture.Manager, FPlatformTime::Seconds(), Ready);
	TestEqual(TEXT("Only healthy entities receive actions"), Ready.Num(), 17);
	TestTrue(TEXT("The malformed row has no action"), Fixture.HeldAction(Entities.Last()).IsEmpty());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassNNEWorldRecoveryTest, "Schola.Mass.NNE.WorldRecovery",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassNNEWorldRecoveryTest::RunTest(const FString&)
{
	const auto		  Initialize = [](const FMassEntityView&, int32) {};
	FScholaMassPolicy OldPolicy;
	FString			  Error;
	{
		FNNEMassFixture Old;
		OldPolicy = Old.CreatePolicy(2, 4096, Error);
		if (!TestTrue(TEXT("Create policy in original world"), OldPolicy.IsValid()))
		{
			return false;
		}
		TArray<FMassEntityHandle> Entities;
		OldPolicy.BatchCreateEntities(Old.Manager, {}, 4096, Entities, Initialize);
		TestEqual(TEXT("Begin a full request before world destruction"), Old.Submit(OldPolicy, Entities, 5), ENPCBackgroundStatus::Pending);
	}
	TestFalse(TEXT("Destroyed world's policy is invalid before GC"), OldPolicy.IsValid());
	FNNEMassFixture Fresh;
	const auto		NewPolicy = Fresh.CreatePolicy(2, 64, Error);
	if (!TestTrue(TEXT("Create policy in replacement world"), NewPolicy.IsValid()))
	{
		return false;
	}
	TArray<FMassEntityHandle> Entities;
	OldPolicy.BatchCreateEntities(Fresh.Manager, {}, 1, Entities, Initialize);
	TestTrue(TEXT("Old policy cannot spawn into replacement world"), Entities.IsEmpty());
	NewPolicy.BatchCreateEntities(Fresh.Manager, {}, 1, Entities, Initialize);
	TestEqual(TEXT("Fresh world accepts inference"), Fresh.Submit(NewPolicy, Entities, 9), ENPCBackgroundStatus::Pending);
	if (!TestTrue(TEXT("Fresh world finishes inference"), Fresh.WaitForTerminalRows(NewPolicy)))
	{
		return false;
	}
	TArray<FMassEntityHandle> Ready;
	Fresh.Bridge.Drain(Fresh.Manager, FPlatformTime::Seconds(), Ready);
	const auto Action = Fresh.HeldAction(Entities[0]);
	TestTrue(TEXT("Only the new world's result is delivered"), Ready.Num() == 1 && Action.Num() == 1 && Action[0] == 18);
	return true;
}
#endif
