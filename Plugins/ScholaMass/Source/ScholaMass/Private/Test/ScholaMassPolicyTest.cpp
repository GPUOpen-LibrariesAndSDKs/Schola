// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#include "ScholaMassBridgeTestTypes.h"
#if WITH_DEV_AUTOMATION_TESTS
	#include "Misc/AutomationTest.h"
	#include "Misc/ScopeExit.h"
	#include "Misc/App.h"
	#include "Inference/ScholaInferenceSettings.h"
	#include <limits>
	#include "ScholaMassInferenceSubsystem.h"
	#include "ScholaMassPolicy.h"
	#include "MassEntitySubsystem.h"
	#include "MassEntityView.h"
	#include "MassExecutor.h"
	#include "MassProcessingContext.h"
	#include "Spaces/BoxSpace.h"
	#include "Spaces/DictSpace.h"
	#include "Spaces/MultiDiscreteSpace.h"

namespace
{
	FScholaMassPolicyConfig TestConfig(UNPCBackgroundBackendProvider* Provider)
	{
		FScholaMassPolicyConfig Config;
		Config.Provider = Provider;
		const auto Space = TInstancedStruct<FSpace>::Make<FBoxSpace>(TArray<float>{ -100000 }, TArray<float>{ 100000 });
		Config.Definition = FInteractionDefinition(Space, Space);
		return Config;
	}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassConfiguredCapacityTest, "Schola.Mass.Policy.ConfiguredCapacity",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassConfiguredCapacityTest::RunTest(const FString&)
{
	auto*		 Settings = GetMutableDefault<UScholaInferenceSettings>();
	const int32	 PreviousBindings = Settings->MaxWorldBindings;
	const int32	 PreviousActionMiB = Settings->MaxWorldActionMiB;
	const double PreviousFixedDelta = FApp::GetFixedDeltaTime();
	const bool	 bPreviouslyFixed = FApp::UseFixedTimeStep();
	Settings->MaxWorldBindings = 200000;
	Settings->MaxWorldActionMiB = 1;
	FApp::SetFixedDeltaTime(1.0 / 30);
	FApp::SetUseFixedTimeStep(true);
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(false);
		Settings->MaxWorldBindings = PreviousBindings;
		Settings->MaxWorldActionMiB = PreviousActionMiB;
		FApp::SetFixedDeltaTime(PreviousFixedDelta);
		FApp::SetUseFixedTimeStep(bPreviouslyFixed);
	};
	auto* Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto& Bridge = FScholaMassTestAccess::Bridge(*Service);
	auto& Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();

	constexpr int32 Rows = 17000;
	auto			Config = TestConfig(NewObject<UScholaMassTestRowProvider>(World));
	Config.MaxPendingRows = 20000;
	Config.MaxPendingBytes = Rows * 2 * sizeof(float);
	Config.MaxRowsPerFrame = 20000;
	FString	   Error;
	const auto Policy = Service->CreatePolicy(Config, Error);
	if (!TestTrue(TEXT("Create policy with byte override: ") + Error, Policy.IsValid()))
	{
		return false;
	}
	TestEqual(TEXT("Effective admission cap uses configured bytes and model width"), Policy.GetMaxRowsPerFrame(), Rows);
	TestTrue(TEXT("Accept a binding count above the old default"), Bridge.CanBind(Policy.GetBucketId(), 200000));
	TestFalse(TEXT("Reject one past the configured count"), Bridge.CanBind(Policy.GetBucketId(), 200001));

	FDeterministicBatchBackendSettings Wide;
	Wide.ActionSize = 32;
	auto WideScheduler = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), MakeShared<FDeterministicBatchBackend>(Wide));
	if (!TestTrue(TEXT("Create wider scheduler"), WideScheduler.IsValid()))
	{
		return false;
	}
	Bridge.AddBucket(-2, WideScheduler.ToSharedRef());
	TestTrue(TEXT("Wide rows fit exactly within configured action payload"), Bridge.CanBind(-2, 8192));
	TestFalse(TEXT("Wide rows cannot exceed configured action payload"), Bridge.CanBind(-2, 8193));

	TArray<FMassEntityHandle> Entities;
	Policy.BatchCreateEntities(Manager, {}, Rows, Entities, [](const FMassEntityView&, int32) {});
	TSet<uint16> Phases;
	const double Due = FPlatformTime::Seconds() - 1;
	for (const auto Entity : Entities)
	{
		auto& Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity);
		Phases.Add(Schedule.PhaseSlot);
		Schedule.NextDueTime = Due;
	}
	TestEqual(TEXT("Ten decisions per second use three phases at a 30 Hz fixed step"), Phases.Num(), 3);
	auto* Gather = NewObject<UScholaMassTestGather>(World);
	Gather->GlobalMaxRowsPerFrame = Rows;
	Gather->CallInitialize(World, Manager.AsShared());
	UE::Mass::FProcessingContext Context(Manager, 1.f / 30);
	UE::Mass::Executor::Run(*Gather, Context);
	TestEqual(TEXT("Gather submits above the former hard ceiling"), Policy.GetStats().Scheduler.AcceptedRows, int64(Rows));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassPolicySizingTest, "Schola.Mass.Policy.CreateAndSize",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassPolicySizingTest::RunTest(const FString&)
{
	auto*	World = UWorld::CreateWorld(EWorldType::Game, false);
	auto*	Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	FString Error;

	TestFalse(TEXT("A model or provider is required"), Service->CreatePolicy(FScholaMassPolicyConfig(), Error).IsValid());
	TestTrue(TEXT("Missing model is explained: ") + Error, Error.Contains(TEXT("Model")));

	auto* Provider = NewObject<UScholaMassTestRowProvider>(World);

	// 20,000 agents at 10 Hz: half of the 100 ms age limit is 10,000 rows; half of that per frame.
	auto* Asset = NewObject<UScholaMassPolicyAsset>(World);
	Asset->Config = TestConfig(Provider);
	Asset->Config.ExpectedAgents = 20000;
	Asset->Config.WorkerCount = 3;
	const FScholaMassPolicy Policy = Service->CreatePolicy(Asset->Config, Error);
	if (!TestTrue(TEXT("Policy created: ") + Error, Policy.IsValid()))
	{
		World->DestroyWorld(false);
		return false;
	}
	TestEqual(TEXT("Pending rows sized from crowd and age limit"), Policy.GetSettings().MaxPendingRows, 10000);
	TestEqual(TEXT("Half the queue admitted per frame"), Policy.GetMaxRowsPerFrame(), 5000);
	TestEqual(TEXT("Workers forwarded"), Policy.GetSettings().WorkerCount, 3);
	TestEqual(TEXT("Period from decision rate"), Policy.GetPeriodSeconds(), .1f);
	TestEqual(TEXT("Sizes from the definition"), Policy.GetObservationSize() * 10 + Policy.GetActionSize(), 11);
	TestTrue(TEXT("Byte limit fits the row limit"),
		Policy.GetSettings().MaxPendingBytes >= int64(Policy.GetSettings().MaxPendingRows) * 2 * sizeof(float));

	FScholaMassPolicyConfig WrongSize = TestConfig(NewObject<UScholaMassTestRowProvider>(World));
	WrongSize.ExpectedObservationSize = 64;
	TestFalse(TEXT("Size mismatch with the crowd is rejected"), Service->CreatePolicy(WrongSize, Error).IsValid());
	TestTrue(TEXT("Size mismatch is explained: ") + Error, Error.Contains(TEXT("expects 64")));

	// Small crowds keep at least 4,096 rows (or the whole crowd) of queue.
	auto*					SmallProvider = NewObject<UScholaMassTestRowProvider>(World);
	FScholaMassPolicyConfig Small = TestConfig(SmallProvider);
	Small.ExpectedAgents = 300;
	TestEqual(TEXT("Small crowd queue holds the crowd"), Service->CreatePolicy(Small, Error).GetSettings().MaxPendingRows, 300);

	auto*					OverrideProvider = NewObject<UScholaMassTestRowProvider>(World);
	FScholaMassPolicyConfig Override = TestConfig(OverrideProvider);
	Override.MaxPendingRows = 100;
	Override.MaxRowsPerFrame = 500;
	AddExpectedMessagePlain(TEXT("exceeds MaxPendingRows"), ELogVerbosity::Warning);
	const FScholaMassPolicy Clamped = Service->CreatePolicy(Override, Error);
	TestEqual(TEXT("Explicit queue limit kept"), Clamped.GetSettings().MaxPendingRows, 100);
	TestEqual(TEXT("Per-frame cap clamped to the queue"), Clamped.GetMaxRowsPerFrame(), 100);
	World->DestroyWorld(false);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassPolicyReleaseSlotTest, "Schola.Mass.Policy.ReleaseSlot",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassPolicyReleaseSlotTest::RunTest(const FString&)
{
	auto*					World = UWorld::CreateWorld(EWorldType::Game, false);
	auto*					Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	FString					Error;
	FScholaMassPolicyConfig Config = TestConfig(NewObject<UScholaMassTestRowProvider>(World));
	Config.MaxPendingRows = 100;
	Config.MaxRowsPerFrame = 100;
	Config.MaxActionAgeMs = 0;
	const FScholaMassPolicy Policy = Service->CreatePolicy(Config, Error);
	if (!TestTrue(TEXT("Policy created: ") + Error, Policy.IsValid()))
	{
		World->DestroyWorld(false);
		return false;
	}

	auto&					  Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	TArray<FMassEntityHandle> Entities;
	Policy.BatchCreateEntities(Manager, {}, 10, Entities, [](const FMassEntityView&, int32) {});
	auto&	   Bridge = FScholaMassTestAccess::Bridge(*Service);
	const auto Scheduler = Bridge.GetScheduler(Policy.GetBucketId());
	TestEqual(TEXT("Submit all ten rows"), Bridge.Submit(Policy.GetBucketId(), Manager, Entities, [](TArrayView<float> Rows) { for (float& Value : Rows) { Value = 3; } }, FPlatformTime::Seconds()), ENPCBackgroundStatus::Pending);
	for (const FMassEntityHandle Entity : MakeArrayView(Entities).Left(4))
	{
		Policy.ReleaseSlot(Manager, Entity);
	}

	const double Deadline = FPlatformTime::Seconds() + 5;
	while (Scheduler->GetStats().CompletedRows < Entities.Num() && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.001f);
	}
	TArray<FMassEntityHandle> Ready;
	Bridge.Drain(Manager, FPlatformTime::Seconds(), Ready);
	TestEqual(TEXT("Only the six unreleased entities receive results"), Ready.Num(), 6);
	for (const FMassEntityHandle Entity : MakeArrayView(Entities).Left(4))
	{
		TestFalse(TEXT("Released entity does not receive a late result"), Ready.Contains(Entity));
	}
	World->DestroyWorld(false);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassPolicyWorldTest, "Schola.Mass.Policy.WorldOwnership",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassPolicyWorldTest::RunTest(const FString&)
{
	auto* WorldA = UWorld::CreateWorld(EWorldType::Game, false);
	auto* WorldB = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		WorldB->DestroyWorld(false);
		WorldA->DestroyWorld(false);
	};
	auto&	   ManagerA = WorldA->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	auto&	   ManagerB = WorldB->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	auto*	   ServiceA = WorldA->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto*	   ServiceB = WorldB->GetSubsystem<UScholaMassInferenceSubsystem>();
	FString	   Error;
	const auto A = ServiceA->CreatePolicy(TestConfig(NewObject<UScholaMassTestRowProvider>(WorldA)), Error);
	const auto B = ServiceB->CreatePolicy(TestConfig(NewObject<UScholaMassTestRowProvider>(WorldB)), Error);
	if (!TestTrue(TEXT("Create policies in both worlds"), A.IsValid() && B.IsValid()))
	{
		return false;
	}

	const auto				  Initialize = [](const FMassEntityView&, int32) {};
	TArray<FMassEntityHandle> EntitiesA, EntitiesB;
	A.BatchCreateEntities(ManagerB, {}, 1, EntitiesB, Initialize);
	TestTrue(TEXT("Foreign manager cannot create an entity"), EntitiesB.IsEmpty());
	A.BatchCreateEntities(ManagerA, {}, 1, EntitiesA, Initialize);
	B.BatchCreateEntities(ManagerB, {}, 1, EntitiesB, Initialize);
	if (!TestTrue(TEXT("Each world creates its own entity"), EntitiesA.Num() == 1 && EntitiesB.Num() == 1))
	{
		return false;
	}
	TestEqual(TEXT("Bucket IDs collide across worlds"), A.GetBucketId(), B.GetBucketId());
	TestEqual(TEXT("Entity handles collide across worlds"), EntitiesA[0], EntitiesB[0]);
	A.ReleaseSlot(ManagerB, EntitiesB[0]);
	TestEqual(TEXT("Foreign release preserves the owner slot"), A.GetStats().Agents, 1);
	TestEqual(TEXT("Foreign release preserves the foreign slot"), B.GetStats().Agents, 1);
	TestEqual(TEXT("Foreign policy cannot read this world's stats"), ServiceB->GetPolicyStats(A).Agents, 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassPolicyAdmissionTest, "Schola.Mass.Policy.SharedAdmission",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassPolicyAdmissionTest::RunTest(const FString&)
{
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(false);
	};
	auto*	Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	FString Error;
	auto	Config = TestConfig(NewObject<UScholaMassTestRowProvider>(World));
	Config.MaxRowsPerFrame = 2;
	const auto A = Service->CreatePolicy(Config, Error);
	const auto Same = Service->CreatePolicy(Config, Error);
	Config.MaxRowsPerFrame = 5;
	const auto B = Service->CreatePolicy(Config, Error);
	if (!TestTrue(TEXT("Create all policies"), A.IsValid() && Same.IsValid() && B.IsValid()))
	{
		return false;
	}

	const auto& Bridge = FScholaMassTestAccess::Bridge(*Service);
	TestEqual(TEXT("Equal admission limits share a bucket"), A.GetBucketId(), Same.GetBucketId());
	TestNotEqual(TEXT("Different admission limits have different buckets"), A.GetBucketId(), B.GetBucketId());
	TestEqual(TEXT("Original cap remains two"), Bridge.GetRowsPerFrame(A.GetBucketId()), 2);
	TestEqual(TEXT("New cap is five"), Bridge.GetRowsPerFrame(B.GetBucketId()), 5);
	TestEqual(TEXT("Original stats agree with the live cap"), A.GetStats().MaxRowsPerFrame, Bridge.GetRowsPerFrame(A.GetBucketId()));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassPolicyBoundaryFuzzTest, "Schola.Mass.Policy.BoundaryFuzz",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassPolicyBoundaryFuzzTest::RunTest(const FString&)
{
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(false);
	};
	auto*	   Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	const auto Defaults = TestConfig(NewObject<UScholaMassTestRowProvider>(World));
	const auto Reject = [&](auto Field, auto Value) {
		auto Config = Defaults;
		Config.*Field = Value;
		FString Error;
		TestFalse(TEXT("Malformed policy rejected"), Service->CreatePolicy(Config, Error).IsValid());
		TestFalse(TEXT("Policy failure is diagnosed"), Error.IsEmpty());
	};
	using FConfig = FScholaMassPolicyConfig;
	for (float Rate : { 0.f, -1.f, std::numeric_limits<float>::denorm_min(),
			 std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() })
	{
		Reject(&FConfig::DecisionHz, Rate);
	}
	Reject(&FConfig::MaxActionAgeMs, std::numeric_limits<float>::quiet_NaN());
	Reject(&FConfig::ExpectedAgents, MIN_int32);
	Reject(&FConfig::MaxPendingRows, MIN_int32);
	Reject(&FConfig::MaxRowsPerFrame, -1);
	Reject(&FConfig::ExpectedObservationSize, MAX_int32);
	Reject(&FConfig::ExpectedActionSize, -1);
	auto	Malformed = Defaults;
	FString SchemaError;
	Malformed.Definition.ObsSpaceDefn = TInstancedStruct<FSpace>::Make<FMultiDiscreteSpace>(TArray<int32>{ MAX_int32, MAX_int32, 3 });
	TestFalse(TEXT("An overflowing composite width cannot alias a one-float model"),
		Service->CreatePolicy(Malformed, SchemaError).IsValid());
	auto Nested = Defaults.Definition.ObsSpaceDefn;
	for (int32 Depth = 0; Depth < 70; ++Depth)
	{
		FDictSpace Parent;
		Parent.Spaces.Add(TEXT("child"), MoveTemp(Nested));
		Nested = TInstancedStruct<FSpace>::Make<FDictSpace>(MoveTemp(Parent));
	}
	Malformed.Definition.ObsSpaceDefn = MoveTemp(Nested);
	TestFalse(TEXT("Overly deep definition rejected before reflection serializes it"),
		Service->CreatePolicy(Malformed, SchemaError).IsValid());

	auto Extreme = Defaults;
	Extreme.DecisionHz = MAX_flt / 100.0f;
	TestFalse(TEXT("Reject a period too small for useful Mass scheduling"), Service->CreatePolicy(Extreme, SchemaError).IsValid());
	Extreme.DecisionHz = 1000.f;
	Extreme.MaxActionAgeMs = MAX_flt;
	Extreme.ExpectedAgents = MAX_int32;
	FString	   Error;
	const auto Policy = Service->CreatePolicy(Extreme, Error);
	if (!TestTrue(TEXT("Finite configuration normalizes without overflowing: ") + Error, Policy.IsValid()))
	{
		return false;
	}
	TestTrue(TEXT("Actual queue respects byte capacity"),
		int64(Policy.GetSettings().MaxPendingRows) * 2 * sizeof(float) <= Policy.GetSettings().MaxPendingBytes);
	TestTrue(TEXT("Admission remains within the effective cap"), Policy.GetMaxRowsPerFrame() <= Policy.GetSettings().MaxPendingRows);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassBindingBoundaryFuzzTest, "Schola.Mass.Binding.BoundaryFuzz",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FScholaMassBindingBoundaryFuzzTest::RunTest(const FString&)
{
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	auto* ForeignWorld = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		ForeignWorld->DestroyWorld(false);
		World->DestroyWorld(false);
	};
	auto*	   Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto&	   Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	auto&	   ForeignManager = ForeignWorld->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	auto&	   Bridge = FScholaMassTestAccess::Bridge(*Service);
	FString	   Error;
	const auto Policy = Service->CreatePolicy(TestConfig(NewObject<UScholaMassTestRowProvider>(World)), Error);
	if (!TestTrue(TEXT("Create policy: ") + Error, Policy.IsValid()))
	{
		return false;
	}
	const auto				  Initialize = [](const FMassEntityView&, int32) {};
	const UScriptStruct*	  BadTypes[] = { nullptr, TBaseStructure<FVector>::Get(), FScholaInferenceBucketFragment::StaticStruct() };
	const auto				  Reserved = Manager.ReserveEntity();
	TArray<FMassEntityHandle> Entities;
	for (const UScriptStruct* Type : BadTypes)
	{
		Policy.BatchCreateEntities(Manager, MakeArrayView(&Type, 1), 1, Entities, Initialize);
	}
	TestTrue(TEXT("Invalid archetype types leave the world untouched"), Entities.IsEmpty());
	Policy.BatchCreateEntities(Manager, {}, 2, Entities, Initialize);
	TestFalse(TEXT("Reject a crowd beyond the world binding limit before allocating"), Bridge.CanBind(Policy.GetBucketId(), MAX_int32));
	if (!TestEqual(TEXT("Valid creation recovers"), Entities.Num(), 2))
	{
		Manager.ReleaseReservedEntity(Reserved);
		return false;
	}
	Policy.BatchCreateEntities(Manager, {}, MAX_int32, Entities, Initialize);
	TestEqual(TEXT("Handle-array size overflow rejected"), Entities.Num(), 2);

	auto& State = Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entities[0]);
	auto& Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entities[0]);
	for (int32 Iteration = 0; Iteration < 8; ++Iteration)
	{
		auto				Inputs = Entities;
		int32				Bucket = Policy.GetBucketId();
		FMassEntityManager* InputManager = &Manager;
		const auto			OriginalState = State;
		const auto			OriginalSchedule = Schedule;
		switch (Iteration)
		{
			case 0:
				Inputs[0] = Reserved;
				break;
			case 1:
				Inputs[1] = Inputs[0];
				break;
			case 2:
				Inputs[0] = FMassEntityHandle(MAX_int32, MAX_int16);
				break;
			case 3:
				Bucket = INDEX_NONE;
				break;
			case 4:
				InputManager = &ForeignManager;
				break;
			case 5:
				++State.SlotSerial;
				break;
			case 6:
				Schedule.PeriodSeconds = -1;
				break;
			default:
				Schedule.NextDueTime = std::numeric_limits<double>::quiet_NaN();
				break;
		}
		TestEqual(TEXT("Bad binding cannot dispatch inference"), Bridge.Submit(Bucket, *InputManager, Inputs, [](TArrayView<float>) {}, FPlatformTime::Seconds()), ENPCBackgroundStatus::Invalid);
		TestEqual(TEXT("Malformed request leaves valid slots intact"), Policy.GetStats().Agents, 2);
		State = OriginalState;
		Schedule = OriginalSchedule;
	}

	Manager.ReleaseReservedEntity(Reserved);
	TestEqual(TEXT("A sound binding still accepts work"), Bridge.Submit(Policy.GetBucketId(), Manager, Entities, [](TArrayView<float> Input) { for (float& Value : Input) { Value = 3; } }, FPlatformTime::Seconds()), ENPCBackgroundStatus::Pending);
	return true;
}
#endif
