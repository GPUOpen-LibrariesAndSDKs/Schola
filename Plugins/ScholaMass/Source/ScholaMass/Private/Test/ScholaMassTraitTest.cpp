// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "ScholaMassTraitTestTypes.h"
#if WITH_DEV_AUTOMATION_TESTS
	#include "Async/TaskGraphInterfaces.h"
	#include "MassEntityConfigAsset.h"
	#include "MassEntitySubsystem.h"
	#include "MassSimulationSubsystem.h"
	#include "MassSpawnerSubsystem.h"
	#include "Misc/AutomationTest.h"
	#include "Misc/ScopeExit.h"
	#include "ScholaMassBridgeTestTypes.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FScholaMassTraitSpawnTest, "Schola.Mass.Trait.SpawnAndInfer",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)
bool FScholaMassTraitSpawnTest::RunTest(const FString&)
{
	auto* World = UWorld::CreateWorld(EWorldType::Game, false);
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(false);
	};
	auto& Manager = World->GetSubsystem<UMassEntitySubsystem>()->GetMutableEntityManager();
	auto* Spawner = World->GetSubsystem<UMassSpawnerSubsystem>();
	auto* Simulation = World->GetSubsystem<UMassSimulationSubsystem>();
	auto* Asset = NewObject<UScholaMassPolicyAsset>(World);
	Asset->Config.Provider = NewObject<UScholaMassTestRowProvider>(Asset);
	Asset->Config.MaxActionAgeMs = 0;

	TArray<FMassEntityHandle> Entities;
	const auto				  Spawn = [&](TSubclassOf<UScholaMassAgentAdapter> Adapter) {
		auto* EntityConfig = NewObject<UMassEntityConfigAsset>(World);
		EntityConfig->GetMutableConfig().AddTrait(*NewObject<UScholaMassTraitTestData>(EntityConfig));
		auto* Trait = NewObject<UScholaMassInferenceTrait>(EntityConfig);
		Trait->Policy = Asset;
		Trait->Adapter = Adapter;
		EntityConfig->GetMutableConfig().AddTrait(*Trait);
		Spawner->SpawnEntities(EntityConfig->GetOrCreateEntityTemplate(*World), 1, Entities);
	};

	Spawn(UScholaMassTraitTestAdapter::StaticClass());
	Spawn(UScholaMassTraitTestOtherAdapter::StaticClass());
	Spawn(UScholaMassTraitTestAdapter::StaticClass());
	if (!TestEqual(TEXT("The normal Mass spawner creates all three entities"), Entities.Num(), 3))
	{
		return false;
	}
	const auto Bucket = [&](FMassEntityHandle Entity) {
		const auto* Binding = Manager.GetConstSharedFragmentDataPtr<FScholaInferenceBucketFragment>(Entity);
		return Binding ? Binding->BucketId : INDEX_NONE;
	};
	if (!TestTrue(TEXT("The trait attached a valid policy"), Bucket(Entities[0]) != INDEX_NONE))
	{
		return false;
	}
	TestEqual(TEXT("Same adapter and policy share a bucket"), Bucket(Entities[0]), Bucket(Entities[2]));
	TestTrue(TEXT("Different adapters stay in different buckets"), Bucket(Entities[0]) != Bucket(Entities[1]));

	World->BeginPlay();
	const auto	 Value = [&](int32 Index) { return Manager.GetFragmentDataChecked<FScholaMassTraitTestFragment>(Entities[Index]).Output; };
	const double Until = FPlatformTime::Seconds() + 2;
	while (FPlatformTime::Seconds() < Until && (Value(0) == 0 || Value(1) == 0 || Value(2) == 0))
	{
		const auto Completion = FGraphEvent::CreateGraphEvent();
		Simulation->GetMutablePhaseManager().TriggerPhase(EMassProcessingPhase::PrePhysics, 1.f / 60, Completion);
		Completion->DispatchSubsequents();
		FTaskGraphInterface::Get().WaitUntilTaskCompletes(Completion, ENamedThreads::GameThread);
		FPlatformProcess::SleepNoStats(.001f);
	}
	TestEqual(TEXT("The first adapter delivered the action"), Value(0), 6.f);
	TestEqual(TEXT("The other adapter handled its own entity"), Value(1), 106.f);
	TestEqual(TEXT("The first processor pair handled its whole cohort"), Value(2), 6.f);
	return true;
}
#endif
