// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#include "ScholaMassBridgeTestTypes.h"
#if WITH_DEV_AUTOMATION_TESTS
	#include "Misc/AutomationTest.h"
	#include "Misc/ScopeExit.h"
	#include "ScholaMassInferenceBridge.h"
	#include "Test/Inference/DeterministicBatchBackend.h"
	#include "MassEntityManager.h"
	#include "MassEntityManagerStorage.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassBridgeTest, "Schola.Mass.Bridge.LifetimeRoutingAndMigration",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassBridgeTest::RunTest(const FString&)
{
	auto Manager = MakeShared<FMassEntityManager>();
	Manager->Initialize(FMassEntityManagerStorageInitParams(TInPlaceType<FMassEntityManager_InitParams_Concurrent>()));
	const UScriptStruct*		   Types[] = { FScholaInferenceScheduleFragment::StaticStruct(), FScholaInferenceStateFragment::StaticStruct() };
	const auto					   Archetype = Manager->CreateArchetype(MakeArrayView(Types));
	FScholaInferenceBucketFragment Bucket;
	Bucket.BucketId = 1;
	FMassArchetypeSharedFragmentValues Values;
	Values.Add(Manager->GetOrCreateConstSharedFragment(Bucket));
	Values.Sort();
	FDeterministicBatchBackendSettings B;
	B.ObservationSize = B.ActionSize = 1;
	auto							Backend = MakeShared<FDeterministicBatchBackend>(B);
	FNPCBackgroundSchedulerSettings Settings;
	Settings.DefaultMaxAgeMs = 60000;
	Settings.WorkerCount = 2;
	Settings.MaxBatchSize = 2;
	auto					   Scheduler = FNPCBackgroundScheduler::Create(Settings, Backend);
	FScholaMassInferenceBridge Bridge;
	Bridge.AddBucket(1, Scheduler.ToSharedRef());
	const double Epoch = FPlatformTime::Seconds() - 1;
	auto		 Add = [&]() {
		const auto E = Manager->CreateEntity(Archetype, Values);
		Bridge.InitializeSlot(*Manager, E, 1, Manager->GetFragmentDataChecked<FScholaInferenceScheduleFragment>(E),
			Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(E), Epoch);
		return E;
	};
	const auto A = Add(), Removed = Add(), Migrated = Add();
	Backend->SetGateOpen(false);
	TArray<FMassEntityHandle> Entities = { Migrated, Removed, A };
	TestTrue(TEXT("Submit shuffled handles"), Bridge.Submit(1, *Manager, Entities, [](TArrayView<float> Rows) { Rows[0]=30;Rows[1]=20;Rows[2]=10; }, Epoch) == ENPCBackgroundStatus::Pending);
	TestEqual(TEXT("A busy bucket is skipped before gather"), Bridge.GetGatherRows(1, Epoch), 0);
	TestTrue(TEXT("Held in flight"), Backend->WaitForBlockedCalls(1));
	const int32 OldSlot = Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(Removed).Slot;
	Bridge.ReleaseSlot(Removed, Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(Removed));
	Manager->DestroyEntity(Removed);
	const auto Replacement = Add();
	TestEqual(TEXT("Mass index reused"), Replacement.Index, Removed.Index);
	TestTrue(TEXT("Reused index changes serial"), Replacement.SerialNumber != Removed.SerialNumber);
	TestEqual(TEXT("Binding slot reused"), Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(Replacement).Slot, OldSlot);
	Manager->AddTagToEntity(Migrated, FScholaMassMigrationTestTag::StaticStruct());
	Backend->SetGateOpen(true);
	const double Deadline = FPlatformTime::Seconds() + 5;
	while (Scheduler->GetStats().CompletedRows < 3 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.0001f);
	}
	TArray<FMassEntityHandle> Ready;
	Bridge.Drain(*Manager, Epoch + .01, Ready);
	TestEqual(TEXT("Only live original handles"), Ready.Num(), 2);
	for (auto Entity : Ready)
	{
		Bridge.MarkDelivered(Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity));
	}
	auto Action = [&](FMassEntityHandle E) { return Bridge.GetHeldAction(Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(E)); };
	TestTrue(TEXT("Replacement never receives old action"), Action(Replacement).IsEmpty());
	TestTrue(TEXT("Shuffled routing A"), !Action(A).IsEmpty() && Action(A)[0] == 20);
	TestTrue(TEXT("Migration preserves routing"), !Action(Migrated).IsEmpty() && Action(Migrated)[0] == 60);
	TestTrue(TEXT("Handle serial lifetime"), !Manager->IsEntityValid(Removed));
	// Two live managers may have equal indices, but their pending requests and dense tables are independent.
	auto Manager2 = MakeShared<FMassEntityManager>();
	Manager2->Initialize(FMassEntityManagerStorageInitParams(TInPlaceType<FMassEntityManager_InitParams_Concurrent>()));
	auto							   Archetype2 = Manager2->CreateArchetype(MakeArrayView(Types));
	FMassArchetypeSharedFragmentValues Values2;
	Values2.Add(Manager2->GetOrCreateConstSharedFragment(Bucket));
	Values2.Sort();
	const auto E2 = Manager2->CreateEntity(Archetype2, Values2);
	TestEqual(TEXT("Equal index across worlds"), E2.Index, A.Index);
	FScholaMassInferenceBridge OtherWorld;
	const auto				   OtherScheduler = FNPCBackgroundScheduler::Create(Settings, Backend);
	OtherWorld.AddBucket(1, OtherScheduler.ToSharedRef());
	auto& State2 = Manager2->GetFragmentDataChecked<FScholaInferenceStateFragment>(E2);

	OtherWorld.InitializeSlot(*Manager2, E2, 1, Manager2->GetFragmentDataChecked<FScholaInferenceScheduleFragment>(E2), State2, Epoch);
	TArray<FMassEntityHandle> Entities2 = { E2 };
	OtherWorld.Submit(1, *Manager2, Entities2, [](TArrayView<float> Rows) { Rows[0] = 900; }, Epoch);
	while (OtherScheduler->GetStats().CompletedRows < 1 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.0001f);
	}
	OtherWorld.Drain(*Manager2, Epoch + .01, Ready);
	TestTrue(TEXT("A fragment from another world cannot read a coincident slot"),
		OtherWorld.GetHeldAction(Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(A)).IsEmpty());
	TestEqual(TEXT("Second world receives its own result"), Ready.Num(), 1);
	TestTrue(TEXT("Second-world action"), OtherWorld.GetHeldAction(State2).Num() == 1 && OtherWorld.GetHeldAction(State2)[0] == 1800);
	TestTrue(TEXT("First-world action unchanged"), !Action(A).IsEmpty() && Action(A)[0] == 20);
	OtherWorld.Shutdown();
	Manager2->Deinitialize();
	// A ready action stays useful while the next request is still running.
	Entities = { A };
	Bridge.Submit(1, *Manager, Entities, [](TArrayView<float> Rows) { Rows[0] = 100; }, Epoch + .02);
	while (Scheduler->GetStats().CompletedRows < 4 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.0001f);
	}
	Backend->SetGateOpen(false);
	Bridge.Submit(1, *Manager, Entities, [](TArrayView<float> Rows) { Rows[0] = 200; }, Epoch + .03);
	TestTrue(TEXT("Newer call is still running"), Backend->WaitForBlockedCalls(1));
	Bridge.Drain(*Manager, Epoch + .04, Ready);
	TestTrue(TEXT("The earlier fresh result can be applied"), Ready.Num() == 1 && Action(A).Num() == 1 && Action(A)[0] == 200);
	Bridge.MarkDelivered(Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(A));
	Backend->SetGateOpen(true);
	while (Scheduler->GetStats().CompletedRows < 5 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.0001f);
	}
	Bridge.Drain(*Manager, Epoch + .04, Ready);
	TestTrue(TEXT("The newer result can then be applied"), Ready.Num() == 1 && Action(A).Num() == 1 && Action(A)[0] == 400);
	const auto& ReadyState = Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(A);
	TestEqual(TEXT("Fresh action available"), Bridge.GetFreshAction(ReadyState, Epoch + .04).Num(), 1);
	const int64 Drops = Bridge.GetBucketCounters(1).DroppedRows;
	TestTrue(TEXT("Expired action rejected"), Bridge.GetFreshAction(ReadyState, Epoch + 61).IsEmpty());
	Bridge.GetFreshAction(ReadyState, Epoch + 62);
	TestEqual(TEXT("Expiry counted once"), Bridge.GetBucketCounters(1).DroppedRows, Drops + 1);
	Bridge.MarkDelivered(Manager->GetFragmentDataChecked<FScholaInferenceStateFragment>(A));
	// Changing a const shared bucket fragment while work is in flight invalidates the old bucket's result.
	Backend->SetGateOpen(false);
	Bridge.Submit(1, *Manager, Entities, [](TArrayView<float> Rows) { Rows[0] = 300; }, Epoch + .05);
	TestTrue(TEXT("Bucket-change call in flight"), Backend->WaitForBlockedCalls(1));
	FScholaInferenceBucketFragment NewBucket;
	NewBucket.BucketId = 2;
	TestTrue(TEXT("Bucket fragment swapped"), Manager->SwapConstSharedFragmentForEntity(A, Manager->GetOrCreateConstSharedFragment(NewBucket)));
	Backend->SetGateOpen(true);
	while (Scheduler->GetStats().CompletedRows < 6 && FPlatformTime::Seconds() < Deadline)
	{
		FPlatformProcess::SleepNoStats(.0001f);
	}
	Bridge.Drain(*Manager, Epoch + .06, Ready);
	TestTrue(TEXT("Old bucket result rejected"), Ready.IsEmpty());
	TestTrue(TEXT("Held action remains"), !Action(A).IsEmpty() && Action(A)[0] == 400);

	Bridge.Shutdown();
	TestTrue(TEXT("Teardown clears slots"), Action(A).IsEmpty());
	Manager->Deinitialize();
	return true;
}
#endif

#include "MassExecutionContext.h"
void UScholaMassTestGather::WriteObservations(FMassExecutionContext& Context, const FScholaMassObservationRows& Rows)
{
	for (const auto& Row : Rows)
	{
		Row.Values[0] = float(Context.GetEntity(Row.EntityIndex).Index);
	}
}
#if WITH_DEV_AUTOMATION_TESTS
	#include "ScholaMassInferenceSubsystem.h"
	#include "MassEntitySubsystem.h"
	#include "MassExecutor.h"
	#include "MassProcessingContext.h"
	#include "Spaces/BoxSpace.h"
	#include "Engine/World.h"
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassParallelGatherTest, "Schola.Mass.Gather.SequentialEqualsParallel",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassParallelGatherTest::RunTest(const FString&)
{
	auto*							World = UWorld::CreateWorld(EWorldType::Game, false);
	auto*							Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto*							Provider = NewObject<UScholaMassTestRowProvider>(World);
	auto							Space = TInstancedStruct<FSpace>::Make<FBoxSpace>(TArray<float>{ -100000 }, TArray<float>{ 100000 });
	FString							Error;
	FNPCBackgroundSchedulerSettings Settings;
	const int32						Id = Service->AcquireBucket(*Provider, FInteractionDefinition(Space, Space), Settings, Error);
	auto&							Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	const UScriptStruct*			Types[] = { FScholaInferenceScheduleFragment::StaticStruct(), FScholaInferenceStateFragment::StaticStruct() };
	auto							Archetype = Manager.CreateArchetype(MakeArrayView(Types));
	FScholaInferenceBucketFragment	Bucket;
	Bucket.BucketId = Id;
	FMassArchetypeSharedFragmentValues Values;
	Values.Add(Manager.GetOrCreateConstSharedFragment(Bucket));
	Values.Sort();
	TArray<FMassEntityHandle> Entities;
	{
		auto Creation = Manager.BatchCreateEntities(Archetype, Values, 3000, Entities);
	}
	TestFalse(TEXT("Test gather is never installed in game processing phases"), GetDefault<UScholaMassTestGather>()->ShouldAutoAddToGlobalList());
	auto* Gather = NewObject<UScholaMassTestGather>(World);
	Gather->CallInitialize(World, Manager.AsShared());
	auto  Scheduler = FScholaMassTestAccess::Bridge(*Service).GetScheduler(Id);
	int64 ExpectedCompleted = 0;
	for (auto Layout : { ENPCPhaseLayout::ModelAware, ENPCPhaseLayout::PerEntityUniform })
	{
		for (bool bParallel : { false, true })
		{
			Gather->PhaseLayout = Layout;
			int32		 DueCount = 0;
			const double Later = FPlatformTime::Seconds() + .5;
			for (auto Entity : Entities)
			{
				auto& Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity);
				auto& State = Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity);
				FScholaMassTestAccess::Bridge(*Service).InitializeSlot(Manager, Entity, Id, Schedule, State, FPlatformTime::Seconds(), Layout);
				const bool bDue = Entity.Index % 3 == 0;
				Schedule.NextDueTime = bDue ? 0 : Later;
				DueCount += bDue;
			}
			Gather->ParallelGatherMinEntities = bParallel ? 1 : MAX_int32;
			UE::Mass::FProcessingContext Context(Manager, 1.f / 60);
			UE::Mass::Executor::Run(*Gather, Context);
			ExpectedCompleted += DueCount;
			const double Deadline = FPlatformTime::Seconds() + 5;
			while (Scheduler->GetStats().CompletedRows < ExpectedCompleted && FPlatformTime::Seconds() < Deadline)
			{
				FPlatformProcess::SleepNoStats(.0001f);
			}
			TArray<FMassEntityHandle> Ready;
			FScholaMassTestAccess::Bridge(*Service).Drain(Manager, FPlatformTime::Seconds(), Ready);
			TestEqual(TEXT("Only sparse due rows completed"), Ready.Num(), DueCount);
			for (auto Entity : Ready)
			{
				FScholaMassTestAccess::Bridge(*Service).MarkDelivered(Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity));
			}
			for (auto Entity : Entities)
			{
				const auto Row = FScholaMassTestAccess::Bridge(*Service).GetHeldAction(Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity));
				const bool bDue = Entity.Index % 3 == 0;
				if (!TestTrue(TEXT("Sparse gather preserves chunk-local identity"), bDue ? Row.Num() == 1 && Row[0] == 2.f * Entity.Index : Row.IsEmpty()))
				{
					break;
				}
			}
		}
	}
	const FMassEntityHandle Selected[] = { Entities[17], Entities[65], Entities[99] };
	for (auto Entity : Entities)
	{
		Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity).NextDueTime = 0;
	}
	const FMassArchetypeEntityCollection Range(Manager.GetArchetypeForEntity(Selected[0]), Selected, FMassArchetypeEntityCollection::NoDuplicates);
	TestFalse(TEXT("Build the input collection from the spawned archetype"), Range.IsEmpty());
	{
		UE::Mass::FProcessingContext Context(Manager, 1.f / 60);
		UMassProcessor*				 Processors[] = { Gather };
		const int64					 Accepted = Scheduler->GetStats().AcceptedRows;
		UE::Mass::Executor::RunProcessorsView(Processors, Context, MakeArrayView(&Range, 1));
		TestEqual(TEXT("An explicit Mass collection admits only the selected entities"), Scheduler->GetStats().AcceptedRows - Accepted, int64(UE_ARRAY_COUNT(Selected)));
	}
	World->DestroyWorld(false);
	return true;
}
#endif

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassGlobalOldestTest, "Schola.Mass.Gather.OldestAdmissionAcrossBuckets",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassGlobalOldestTest::RunTest(const FString&)
{
	auto*							   World = UWorld::CreateWorld(EWorldType::Game, false);
	auto*							   Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto&							   Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	FDeterministicBatchBackendSettings BackendSettings;
	BackendSettings.ObservationSize = BackendSettings.ActionSize = 1;
	auto BackendA = MakeShared<FDeterministicBatchBackend>(BackendSettings), BackendB = MakeShared<FDeterministicBatchBackend>(BackendSettings);
	auto A = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), BackendA);
	auto B = FNPCBackgroundScheduler::Create(FNPCBackgroundSchedulerSettings(), BackendB);
	FScholaMassTestAccess::Bridge(*Service).AddBucket(1, A.ToSharedRef());
	FScholaMassTestAccess::Bridge(*Service).AddBucket(2, B.ToSharedRef());
	const UScriptStruct*	  Types[] = { FScholaInferenceScheduleFragment::StaticStruct(), FScholaInferenceStateFragment::StaticStruct() };
	const auto				  Archetype = Manager.CreateArchetype(MakeArrayView(Types));
	TArray<FMassEntityHandle> Entities;
	for (int32 BucketId : { 1, 2 })
	{
		FScholaInferenceBucketFragment Bucket;
		Bucket.BucketId = BucketId;
		FMassArchetypeSharedFragmentValues Values;
		Values.Add(Manager.GetOrCreateConstSharedFragment(Bucket));
		Values.Sort();
		auto Entity = Manager.CreateEntity(Archetype, Values);
		Entities.Add(Entity);
		auto& Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity);
		FScholaMassTestAccess::Bridge(*Service).InitializeSlot(Manager, Entity, BucketId, Schedule, Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity), FPlatformTime::Seconds());
		Schedule.NextDueTime = FPlatformTime::Seconds() - (BucketId == 1 ? 1 : 2);
	}
	auto* Gather = NewObject<UScholaMassTestGather>(World);
	Gather->GlobalMaxRowsPerFrame = 1;
	Gather->CallInitialize(World, Manager.AsShared());
	// Reverse age order as well: this catches bucket-order admission regardless
	// of which shared-value chunk happens to be enumerated first by Mass.
	for (int32 OlderId : { 1, 2 })
	{
		const int32 NewerId = 3 - OlderId;
		const int64 AcceptedBefore = A->GetStats().AcceptedRows + B->GetStats().AcceptedRows;
		const int64 NewerBefore = (NewerId == 1 ? A : B)->GetStats().AcceptedRows;
		const int64 DeferredBefore = FScholaMassTestAccess::Bridge(*Service).GetBucketCounters(NewerId).DeferredRows;
		for (int32 I = 0; I < Entities.Num(); ++I)
		{
			Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entities[I]).NextDueTime =
				FPlatformTime::Seconds() - (I + 1 == OlderId ? 2 : 1);
		}
		{
			UE::Mass::FProcessingContext Context(Manager, 1.f / 60);
			UE::Mass::Executor::Run(*Gather, Context);
		}
		const double Deadline = FPlatformTime::Seconds() + 5;
		while (A->GetStats().CompletedRows + B->GetStats().CompletedRows <= AcceptedBefore && FPlatformTime::Seconds() < Deadline)
		{
			FPlatformProcess::SleepNoStats(.0001f);
		}
		auto Newer = OlderId == 1 ? B : A;
		TestEqual(TEXT("Newer bucket cannot spend the shared frame budget"), Newer->GetStats().AcceptedRows, NewerBefore);
		TestEqual(TEXT("Globally oldest entity is admitted first"), A->GetStats().AcceptedRows + B->GetStats().AcceptedRows, AcceptedBefore + 1);
		TestEqual(TEXT("One deferred row is accounted"), FScholaMassTestAccess::Bridge(*Service).GetBucketCounters(NewerId).DeferredRows, DeferredBefore + 1);
		TArray<FMassEntityHandle> Ready;
		FScholaMassTestAccess::Bridge(*Service).Drain(Manager, FPlatformTime::Seconds(), Ready);
		TestTrue(TEXT("Oldest bucket receives its own row"), Ready.Num() == 1 && Ready[0] == Entities[OlderId - 1]);
		for (auto Entity : Ready)
		{
			FScholaMassTestAccess::Bridge(*Service).MarkDelivered(Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entity));
		}
	}
	BackendA->SetGateOpen(false);
	ON_SCOPE_EXIT
	{
		BackendA->SetGateOpen(true);
	};
	TestEqual(TEXT("Start a stalled bucket"), FScholaMassTestAccess::Bridge(*Service).Submit(1, Manager, MakeArrayView(Entities).Left(1), [](TArrayView<float> Rows) { Rows[0] = 1; }, FPlatformTime::Seconds()), ENPCBackgroundStatus::Pending);
	TestTrue(TEXT("The native call is stalled"), BackendA->WaitForBlockedCalls(1));
	const int64 AcceptedA = A->GetStats().AcceptedRows;
	const int64 AcceptedB = B->GetStats().AcceptedRows;
	for (int32 Frame = 0; Frame < 8; ++Frame)
	{
		for (const auto Entity : Entities)
		{
			Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity).NextDueTime = FPlatformTime::Seconds() - 1;
		}
		UE::Mass::FProcessingContext Context(Manager, 1.f / 60);
		UE::Mass::Executor::Run(*Gather, Context);
		const double Deadline = FPlatformTime::Seconds() + 5;
		while (B->GetStats().CompletedRows < AcceptedB + Frame + 1 && FPlatformTime::Seconds() < Deadline)
		{
			FPlatformProcess::SleepNoStats(.0001f);
		}
		TArray<FMassEntityHandle> Ready;
		FScholaMassTestAccess::Bridge(*Service).Drain(Manager, FPlatformTime::Seconds(), Ready);
		if (!TestTrue(TEXT("The healthy bucket still delivers while another bucket stalls"), Ready.Num() == 1 && Ready[0] == Entities[1]))
		{
			break;
		}
		FScholaMassTestAccess::Bridge(*Service).MarkDelivered(Manager.GetFragmentDataChecked<FScholaInferenceStateFragment>(Entities[1]));
	}
	TestEqual(TEXT("No repeated submissions to the stalled bucket"), A->GetStats().AcceptedRows, AcceptedA);
	TestEqual(TEXT("No repeated admission rejection"), A->GetStats().BusyRejections, int64(0));
	World->DestroyWorld(false);
	return true;
}
#endif

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassObserverLifetimeTest, "Schola.Mass.Observer.DestroyAndFragmentRemovalReleaseSlots",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassObserverLifetimeTest::RunTest(const FString&)
{
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(false);
	};
	auto*					Service = World->GetSubsystem<UScholaMassInferenceSubsystem>();
	auto&					Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	FScholaMassPolicyConfig Config;
	Config.Provider = NewObject<UScholaMassTestRowProvider>(World);
	const auto Space = TInstancedStruct<FSpace>::Make<FBoxSpace>(TArray<float>{ -100 }, TArray<float>{ 100 });
	Config.Definition = FInteractionDefinition(Space, Space);
	FString	   Error;
	const auto Policy = Service->CreatePolicy(Config, Error);
	if (!TestTrue(TEXT("Create policy: ") + Error, Policy.IsValid()))
	{
		return false;
	}

	const UScriptStruct* RemovedTypes[] = {
		FScholaInferenceScheduleFragment::StaticStruct(),
		FScholaInferenceStateFragment::StaticStruct(),
		FScholaInferenceBucketFragment::StaticStruct(),
	};
	for (const UScriptStruct* Type : RemovedTypes)
	{
		TArray<FMassEntityHandle> Entities;
		Policy.BatchCreateEntities(Manager, {}, 1, Entities, [](const FMassEntityView&, int32) {});
		TestEqual(TEXT("Creation binds one slot"), Policy.GetStats().Agents, 1);
		Manager.RemoveElementFromEntity(Entities[0], Type);
		TestEqual(FString::Printf(TEXT("Removing %s releases the slot"), *Type->GetName()), Policy.GetStats().Agents, 0);
		Manager.DestroyEntity(Entities[0]);
		TestEqual(TEXT("Destroy after removal leaves no binding"), Policy.GetStats().Agents, 0);
	}

	TArray<FMassEntityHandle> Entities;
	Policy.BatchCreateEntities(Manager, {}, 1, Entities, [](const FMassEntityView&, int32) {});
	Manager.DestroyEntity(Entities[0]);
	TestEqual(TEXT("Destroy with all fragments releases the slot"), Policy.GetStats().Agents, 0);
	return true;
}
#endif
