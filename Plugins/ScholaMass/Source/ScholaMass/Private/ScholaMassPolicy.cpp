// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "ScholaMassPolicy.h"
#include "ScholaMassInferenceSubsystem.h"
#include "LogScholaMass.h"
#include "Inference/NNEBatchBackendProvider.h"
#include "MassEntityManager.h"
#include "MassEntityView.h"
#include "Misc/ScopeLock.h"

namespace
{
	constexpr double QueueAgeFraction = .5;
	constexpr double QueueLookaheadWithoutExpirySeconds = .05;
	constexpr int32	 QueueSharePerPass = 2;
} // namespace

FScholaMassPolicy UScholaMassInferenceSubsystem::CreatePolicy(const FScholaMassPolicyConfig& Config, FString& OutError)
{
	return CreatePolicyInternal(Config, OutError, nullptr);
}

FScholaMassPolicy UScholaMassInferenceSubsystem::CreatePolicyInternal(const FScholaMassPolicyConfig& Config, FString& OutError, const UScholaMassAgentAdapter* Adapter)
{
	check(IsInGameThread());
	OutError.Reset();
	const float PeriodSeconds = Config.DecisionHz > 0 ? 1.f / Config.DecisionHz : 0;
	if (!FScholaInferenceScheduleFragment::IsValidPeriod(PeriodSeconds))
	{
		OutError = TEXT("DecisionHz must be between 0.01 and 1000");
		return {};
	}
	if (Config.ExpectedAgents < 0 || Config.MaxPendingRows < 0 || Config.MaxPendingBytes < 0 || Config.MaxRowsPerFrame < 0 || !FMath::IsFinite(Config.MaxActionAgeMs) || Config.MaxActionAgeMs < 0
		|| Config.ExpectedObservationSize < 0 || Config.ExpectedActionSize < 0)
	{
		OutError = TEXT("Invalid crowd size, tensor width, queue limit, or action age");
		return {};
	}

	UNPCBackgroundBackendProvider* Provider = Config.Provider;
	if (!Provider)
	{
		if (!Config.Model)
		{
			OutError = TEXT("Set FScholaMassPolicyConfig::Model (or Provider)");
			return {};
		}
		UNNEBatchBackendProvider* NNEProvider = NewObject<UNNEBatchBackendProvider>(this);
		NNEProvider->ModelData = Config.Model;
		Provider = NNEProvider;
	}

	// Queue sizing. A row older than MaxActionAgeMs is discarded on apply, so holding more
	// than about half that age of target work only produces stale results.
	// The default submission cap also limits work performed in a single Mass pass.
	FNPCBackgroundSchedulerSettings Settings;
	Settings.WorkerCount = FMath::Clamp(Config.WorkerCount, 1, FNPCBackgroundSchedulerSettings::MaxWorkersPerBucket);
	Settings.MaxBatchSize = FMath::Max(1, Config.MaxBatchSize);
	Settings.DefaultMaxAgeMs = Config.MaxActionAgeMs;
	if (Config.MaxPendingBytes > 0)
	{
		Settings.MaxPendingBytes = Config.MaxPendingBytes;
	}
	if (Config.MaxPendingRows > 0)
	{
		Settings.MaxPendingRows = Config.MaxPendingRows;
	}
	else if (Config.ExpectedAgents > 0)
	{
		const double TargetRowsPerSecond = double(Config.ExpectedAgents) * Config.DecisionHz;
		const double HeldSeconds = Config.MaxActionAgeMs > 0 ? Config.MaxActionAgeMs * QueueAgeFraction / 1000.0 : QueueLookaheadWithoutExpirySeconds;
		Settings.MaxPendingRows = FMath::CeilToInt32(FMath::Clamp(TargetRowsPerSecond * HeldSeconds,
			double(FMath::Min(Settings.MaxPendingRows, Config.ExpectedAgents)), double(Config.ExpectedAgents)));
	}
	int32 RowsPerFrame = Config.MaxRowsPerFrame > 0 ? Config.MaxRowsPerFrame : FMath::Max(1, Settings.MaxPendingRows / QueueSharePerPass);
	if (RowsPerFrame > Settings.MaxPendingRows)
	{
		UE_LOG(LogScholaMass, Warning, TEXT("MaxRowsPerFrame=%d exceeds MaxPendingRows=%d; clamping, since larger submissions are always rejected"),
			RowsPerFrame, Settings.MaxPendingRows);
		RowsPerFrame = Settings.MaxPendingRows;
	}

	const int32 Bucket = AcquireBucket(*Provider, Config.Definition, Settings, OutError, RowsPerFrame, Config.ExpectedObservationSize, Config.ExpectedActionSize, Adapter);
	if (Bucket == INDEX_NONE)
	{
		return {};
	}
	FScholaMassPolicy Policy;
	Policy.Subsystem = this;
	Policy.BucketId = Bucket;
	Policy.PeriodSeconds = PeriodSeconds;
	FScopeLock Lock(&Mutex);
	const auto Scheduler = Bridge.GetScheduler(Bucket);
	Policy.ObservationSize = Scheduler->GetObservationSize();
	Policy.ActionSize = Scheduler->GetActionSize();
	Policy.Settings = Scheduler->GetSettings();
	Policy.MaxActionAgeMs = Policy.Settings.DefaultMaxAgeMs;
	Policy.MaxRowsPerFrame = Bridge.GetRowsPerFrame(Bucket);
	return Policy;
}

FScholaMassPolicyStats UScholaMassInferenceSubsystem::GetPolicyStats(const FScholaMassPolicy& Policy)
{
	if (Policy.Subsystem.Get() != this || !Policy.IsValid())
	{
		return {};
	}
	FScholaMassPolicyStats Stats;
	Stats.MaxRowsPerFrame = Policy.MaxRowsPerFrame;
	TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> Scheduler;
	{
		FScopeLock						Lock(&Mutex);
		const FScholaMassBucketCounters Counters = Bridge.GetBucketCounters(Policy.BucketId);
		Stats.Agents = Counters.Agents;
		Stats.Decisions = Counters.AppliedRows;
		Stats.Deferred = Counters.DeferredRows;
		Stats.Stale = Counters.DroppedRows;
		Scheduler = Bridge.GetScheduler(Policy.BucketId);
	}
	if (Scheduler)
	{
		Stats.Scheduler = Scheduler->GetStats();
	}
	return Stats;
}

void FScholaMassPolicy::BatchCreateEntities(FMassEntityManager& Manager, TConstArrayView<const UScriptStruct*> Fragments, int32 Count,
	TArray<FMassEntityHandle>& OutEntities, TFunctionRef<void(const FMassEntityView&, int32)> Initialize) const
{
	check(IsInGameThread());
	UScholaMassInferenceSubsystem* Owner = Subsystem.Get();
	if (!IsValid() || !Owner->OwnsManager(Manager) || Count <= 0 || Count > MAX_int32 - OutEntities.Num())
	{
		return;
	}
	{
		FScopeLock Lock(&Owner->Mutex);
		if (!Owner->Bridge.CanBind(BucketId, Count))
		{
			UE_LOG(LogScholaMass, Warning, TEXT("The crowd exceeds the world inference binding or action memory budget"));
			return;
		}
	}
	FMassArchetypeCompositionDescriptor Composition;
	for (const UScriptStruct* Type : Fragments)
	{
		if (!Type || !(Type->IsChildOf(FMassFragment::StaticStruct()) || Type->IsChildOf(FMassTag::StaticStruct())))
		{
			return;
		}
		Composition.Add(Type);
	}
	Composition.Add(FScholaInferenceScheduleFragment::StaticStruct());
	Composition.Add(FScholaInferenceStateFragment::StaticStruct());
	const FMassArchetypeHandle Archetype = Manager.CreateArchetype(Composition);

	FScholaInferenceBucketFragment Bucket;
	Bucket.BucketId = BucketId;
	FMassArchetypeSharedFragmentValues Shared;
	Shared.Add(Manager.GetOrCreateConstSharedFragment(Bucket));
	Shared.Sort();

	const int32 First = OutEntities.Num();
	// The schedule observer binds entities when the creation context ends, so the
	// period and the game's own fragments must be filled inside this scope.
	TSharedRef<FMassEntityManager::FEntityCreationContext> Creation = Manager.BatchCreateEntities(Archetype, Shared, Count, OutEntities);
	for (int32 I = 0; I < Count; ++I)
	{
		const FMassEntityView Entity(Manager, OutEntities[First + I]);
		Entity.GetFragmentData<FScholaInferenceScheduleFragment>().PeriodSeconds = PeriodSeconds;
		Initialize(Entity, I);
	}
}

float UScholaMassPolicyLibrary::GetDecisionHz(const FScholaMassPolicy& Policy)
{
	return Policy.GetPeriodSeconds() > 0 ? 1.f / Policy.GetPeriodSeconds() : 0.f;
}

bool FScholaMassPolicy::IsValid() const
{
	const auto* Owner = Subsystem.Get();
	return BucketId != INDEX_NONE && Owner && Owner->bInitialized.Load();
}

FScholaMassPolicyStats FScholaMassPolicy::GetStats() const
{
	UScholaMassInferenceSubsystem* Owner = Subsystem.Get();
	return Owner && BucketId != INDEX_NONE ? Owner->GetPolicyStats(*this) : FScholaMassPolicyStats();
}

void FScholaMassPolicy::ReleaseSlot(FMassEntityManager& Manager, FMassEntityHandle Entity) const
{
	check(IsInGameThread());
	UScholaMassInferenceSubsystem* Owner = Subsystem.Get();
	if (!IsValid() || !Owner->OwnsManager(Manager) || !Manager.IsEntityActive(Entity))
	{
		return;
	}

	const auto* Bucket = Manager.GetConstSharedFragmentDataPtr<FScholaInferenceBucketFragment>(Entity);
	auto*		State = Manager.GetFragmentDataPtr<FScholaInferenceStateFragment>(Entity);
	if (Bucket && Bucket->BucketId == BucketId && State)
	{
		FScopeLock Lock(&Owner->Mutex);
		Owner->Bridge.ReleaseSlot(Entity, *State);
	}
}
