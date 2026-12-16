// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#include "ScholaMassInferenceBridge.h"
#include "ScholaMassCohortScheduler.h"
#include "Inference/ScholaInferenceSettings.h"
#include "Inference/NPCBackgroundBackendProvider.h"
#include "Common/InteractionDefinition.h"
#include "Engine/Engine.h"
#include "Misc/App.h"
#include "Spaces/DictSpace.h"
#include "Spaces/MultiDiscreteSpace.h"
#include "Algo/AllOf.h"
#include <limits>
#include "MassEntityManager.h"
#include <atomic>

namespace
{
	bool IsFresh(double Now, double Sample, float MaxAgeMs)
	{
		return Now >= Sample && (MaxAgeMs <= 0 || Now < Sample + MaxAgeMs * .001);
	}

	std::atomic<uint64> NextSlotSerial{ 1 };
	constexpr double	InvalidRowRetrySeconds = .25;
	constexpr double	InvalidRowJitterStepSeconds = .002;
	constexpr int32		RetryJitterSteps = 64;
	constexpr double	InitialBucketRetrySeconds = .01;
	constexpr int32		MaxBucketRetryExponent = 4;
	constexpr double	MaxBucketRetrySeconds = 2 * InitialBucketRetrySeconds * (1 << MaxBucketRetryExponent);
	constexpr double	RetryClockToleranceSeconds = .03;
	constexpr double	MinFutureScheduleToleranceSeconds = 1.0;

	constexpr int32 MaxWorldBuckets = 32;
	constexpr int32 MaxSpaceDepth = 64;

	double GetFixedReferenceHz()
	{
		const double FixedDelta = FApp::GetFixedDeltaTime();
		if (FApp::UseFixedTimeStep() && FMath::IsFinite(FixedDelta) && FixedDelta > 0)
		{
			return 1.0 / FixedDelta;
		}
		return GEngine && GEngine->bUseFixedFrameRate ? GEngine->FixedFrameRate : FNPCCohortScheduler::DefaultReferenceHz;
	}

	TOptional<int32> GetCheckedWidth(const TInstancedStruct<FSpace>& Space, int32 Depth = 0)
	{
		if (!Space.IsValid() || Space.GetScriptStruct() == FSpace::StaticStruct() || Depth >= MaxSpaceDepth)
		{
			return {};
		}
		int64 Width = 0;
		if (const auto* Dict = Space.GetPtr<FDictSpace>())
		{
			for (const auto& Pair : Dict->Spaces)
			{
				const auto ChildWidth = GetCheckedWidth(Pair.Value, Depth + 1);
				if (!ChildWidth.IsSet())
				{
					return {};
				}
				Width += ChildWidth.GetValue();
			}
		}
		else if (const auto* MultiDiscrete = Space.GetPtr<FMultiDiscreteSpace>())
		{
			for (const int32 High : MultiDiscrete->High)
			{
				if (High <= 0)
				{
					return {};
				}
				Width += High;
			}
		}
		else
		{
			Width = Space.GetPtr<FSpace>()->GetFlattenedSize();
		}
		return Width > 0 && Width <= MAX_int32 ? TOptional<int32>(int32(Width)) : TOptional<int32>();
	}
} // namespace

FScholaMassInferenceBridge::FScholaMassInferenceBridge()
	: MaxBindings(FMath::Max(1, GetDefault<UScholaInferenceSettings>()->MaxWorldBindings))
	, MaxActionBytes(int64(FMath::Max(1, GetDefault<UScholaInferenceSettings>()->MaxWorldActionMiB)) * 1024 * 1024)
{
}

FScholaMassInferenceBridge::~FScholaMassInferenceBridge()
{
	Shutdown();
}
int32 FScholaMassInferenceBridge::AcquireBucket(UNPCBackgroundBackendProvider& Provider,
	const FInteractionDefinition& Definition, const FNPCBackgroundSchedulerSettings& Settings, FString& OutError, const FString& BucketVariant, int32 RowsPerFrame, int32 ExpectedObservations, int32 ExpectedActions)
{
	check(IsInGameThread());
	if (ExpectedObservations < 0 || ExpectedActions < 0)
	{
		OutError = TEXT("Expected tensor widths must not be negative");
		return INDEX_NONE;
	}
	const auto ObservationWidth = GetCheckedWidth(Definition.ObsSpaceDefn);
	const auto ActionWidth = GetCheckedWidth(Definition.ActionSpaceDefn);
	if ((Definition.ObsSpaceDefn.IsValid() && !ObservationWidth.IsSet())
		|| (Definition.ActionSpaceDefn.IsValid() && !ActionWidth.IsSet()))
	{
		OutError = TEXT("Invalid, oversized, or excessively nested interaction definition");
		return INDEX_NONE;
	}

	// Length-prefix each component so custom keys and schemas cannot alias across fields.
	FString Schema, Config;
	FInteractionDefinition::StaticStruct()->ExportText(Schema, &Definition, nullptr, nullptr, PPF_None, nullptr);
	FNPCBackgroundSchedulerSettings::StaticStruct()->ExportText(Config, &Settings, nullptr, nullptr, PPF_None, nullptr);
	const FString ProviderClass = Provider.GetClass()->GetPathName();
	const FString ProviderKey = Provider.GetBucketKey();
	FString		  Key = FString::Printf(TEXT("%d:%s%d:%s%d:%s%d:%s%s"),
		ProviderClass.Len(), *ProviderClass, ProviderKey.Len(), *ProviderKey, Schema.Len(), *Schema, Config.Len(), *Config, *BucketVariant);
	const auto	  MatchesExpected = [&](int32 Obs, int32 Act) {
		if ((ExpectedObservations > 0 && Obs != ExpectedObservations) || (ExpectedActions > 0 && Act != ExpectedActions))
		{
			OutError = FString::Printf(TEXT("The model maps %d observation floats to %d action floats, but the crowd expects %d to %d"),
				Obs, Act, ExpectedObservations, ExpectedActions);
			return false;
		}
		return true;
	};
	for (auto& Pair : Buckets)
	{
		if (Pair.Value.Key == Key)
		{
			const auto& Scheduler = Pair.Value.Scheduler;
			if (!MatchesExpected(Scheduler->GetObservationSize(), Scheduler->GetActionSize()))
			{
				return INDEX_NONE;
			}
			OutError.Reset();
			return Pair.Key;
		}
	}
	if (Buckets.Num() >= MaxWorldBuckets || NextId == MAX_int32)
	{
		OutError = TEXT("This world has exhausted its inference buckets");
		return INDEX_NONE;
	}
	auto Backend = Provider.CreateBackend(OutError);
	if (!Backend && OutError.IsEmpty())
	{
		OutError = TEXT("The provider could not create an inference backend");
	}
	if (!Backend || !MatchesExpected(Backend->GetObservationSize(), Backend->GetActionSize()))
	{
		return INDEX_NONE;
	}
	if ((ObservationWidth.IsSet() && ObservationWidth.GetValue() != Backend->GetObservationSize())
		|| (ActionWidth.IsSet() && ActionWidth.GetValue() != Backend->GetActionSize()))
	{
		OutError = TEXT("Interaction definition widths do not match the model");
		return INDEX_NONE;
	}
	auto Scheduler = FNPCBackgroundScheduler::Create(Settings, Backend.ToSharedRef(), &OutError);
	if (!Scheduler)
	{
		return INDEX_NONE;
	}
	const int32 Id = NextId++;
	AddBucket(Id, Scheduler.ToSharedRef(), RowsPerFrame);
	Buckets.FindChecked(Id).Key = MoveTemp(Key);
	return Id;
}

void FScholaMassInferenceBridge::AddBucket(int32 Id, TSharedRef<FNPCBackgroundScheduler, ESPMode::ThreadSafe> Scheduler, int32 RowsPerFrame)
{
	check(!Buckets.Contains(Id));
	auto& Bucket = Buckets.Add(Id);
	Bucket.Scheduler = Scheduler;
	Bucket.Cohorts = MakeUnique<FNPCCohortScheduler>(Id, GetFixedReferenceHz());
	const int32 Limit = Scheduler->GetSettings().MaxPendingRows;
	Bucket.RowsPerFrame = RowsPerFrame > 0 ? FMath::Min(RowsPerFrame, Limit) : Limit;
}

TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> FScholaMassInferenceBridge::GetScheduler(int32 Id) const
{
	const auto* B = Buckets.Find(Id);
	return B ? B->Scheduler : nullptr;
}
bool FScholaMassInferenceBridge::InitializeSlot(FMassEntityManager& Manager, FMassEntityHandle Entity, int32 BucketId,
	FScholaInferenceScheduleFragment& Schedule, FScholaInferenceStateFragment& State, double Now, TOptional<ENPCPhaseLayout> RequestedLayout)
{
	auto* B = Buckets.Find(BucketId);
	if ((BoundManager && BoundManager != &Manager) || !Manager.IsEntityActive(Entity) || !FMath::IsFinite(Now))
	{
		return false;
	}
	BoundManager = &Manager;
	if (!B || !FScholaInferenceScheduleFragment::IsValidPeriod(Schedule.PeriodSeconds)
		|| (RequestedLayout.IsSet() && RequestedLayout.GetValue() != ENPCPhaseLayout::ModelAware && RequestedLayout.GetValue() != ENPCPhaseLayout::PerEntityUniform))
	{
		ReleaseSlot(Entity, State);
		return false;
	}
	const bool			  bSameBinding = Slots.IsValidIndex(State.Slot) && Slots[State.Slot].Serial == State.SlotSerial && Slots[State.Slot].Entity == Entity && Slots[State.Slot].BucketId == BucketId;
	const ENPCPhaseLayout Layout = RequestedLayout.IsSet() ? RequestedLayout.GetValue() : bSameBinding ? Slots[State.Slot].Layout
																									   : ENPCPhaseLayout::ModelAware;
	auto				  Rephase = [&](FSlot& S) {
		S.Period = Schedule.PeriodSeconds;
		S.Layout = Layout;
		S.Phase = B->Cohorts->Acquire(S.Period, Layout, GetTypeHash(Entity.AsNumber()));
		Schedule.PhaseSlot = S.Phase;
		Schedule.NextDueTime = B->Cohorts->NextDue(S.Period, S.Phase, Now);
	};
	if (bSameBinding)
	{
		auto& S = Slots[State.Slot];
		if (S.Period != Schedule.PeriodSeconds || S.Layout != Layout)
		{
			// Scheduling changes preserve entity lifetime, pending observations,
			// and held/ready actions; only the phase allocation changes.
			B->Cohorts->Release(S.Period, S.Phase);
			Rephase(S);
		}
		if (!FMath::IsFinite(Schedule.NextDueTime) || Schedule.NextDueTime > Now + FMath::Max(MinFutureScheduleToleranceSeconds, double(Schedule.PeriodSeconds)))
		{
			Schedule.NextDueTime = B->Cohorts->NextDue(S.Period, S.Phase, Now);
		}
		return true;
	}
	ReleaseSlot(Entity, State);
	if (!CanBind(BucketId, 1))
	{
		return false;
	}
	ReservedActionBytes += int64(B->Scheduler->GetActionSize()) * sizeof(float);
	State.Slot = Slots.Emplace();
	if (State.Slot == ReadySlots.Num())
	{
		ReadySlots.Add(false);
	}
	auto& S = Slots[State.Slot];
	S.Entity = Entity;
	S.Serial = NextSlotSerial.fetch_add(1, std::memory_order_relaxed);
	S.BucketId = BucketId;
	Rephase(S);
	++B->Counters.Agents;
	State.SlotSerial = S.Serial;
	State.AppliedSerial = 0;
	return true;
}
void FScholaMassInferenceBridge::ReleaseSlot(FMassEntityHandle Entity, FScholaInferenceStateFragment& State)
{
	if (Slots.IsValidIndex(State.Slot))
	{
		auto& S = Slots[State.Slot];
		if (S.Serial == State.SlotSerial && S.Entity == Entity && S.BucketId != INDEX_NONE)
		{
			if (auto* B = Buckets.Find(S.BucketId))
			{
				B->Cohorts->Release(S.Period, S.Phase);
				ReservedActionBytes -= int64(B->Scheduler->GetActionSize()) * sizeof(float);
				--B->Counters.Agents;
			}
			ReadySlots[State.Slot] = false;
			Slots.RemoveAt(State.Slot);
		}
	}
	State = {};
}
FScholaInferenceStateFragment* FScholaMassInferenceBridge::FindBinding(FMassEntityManager& Manager, FMassEntityHandle Entity, int32 Id) const
{
	if (!Manager.IsEntityActive(Entity))
	{
		return nullptr;
	}
	const auto* Schedule = Manager.GetFragmentDataPtr<FScholaInferenceScheduleFragment>(Entity);
	const auto* Bucket = Manager.GetConstSharedFragmentDataPtr<FScholaInferenceBucketFragment>(Entity);
	auto*		State = Manager.GetFragmentDataPtr<FScholaInferenceStateFragment>(Entity);
	if (!Schedule || !FScholaInferenceScheduleFragment::IsValidPeriod(Schedule->PeriodSeconds)
		|| !FMath::IsFinite(Schedule->NextDueTime) || !Bucket || Bucket->BucketId != Id || !State || !Slots.IsValidIndex(State->Slot))
	{
		return nullptr;
	}
	const auto& Slot = Slots[State->Slot];
	return Slot.Serial == State->SlotSerial && Slot.Entity == Entity && Slot.BucketId == Id ? State : nullptr;
}

ENPCBackgroundStatus FScholaMassInferenceBridge::Submit(int32 Id, FMassEntityManager& Manager,
	TConstArrayView<FMassEntityHandle> Entities, TFunctionRef<void(TArrayView<float>)> Fill, double Now)
{
	auto* B = Buckets.Find(Id);
	if (!B || BoundManager != &Manager || Entities.IsEmpty() || !FMath::IsFinite(Now)
		|| Entities.Num() > B->Scheduler->GetSettings().MaxPendingRows)
	{
		return ENPCBackgroundStatus::Invalid;
	}
	FRequest R;
	R.ObsTime = Now;
	R.Entities.Append(Entities.GetData(), Entities.Num());
	TSet<FMassEntityHandle> Seen;
	Seen.Reserve(Entities.Num());
	for (auto Entity : Entities)
	{
		bool bAlreadySeen = false;
		Seen.Add(Entity, &bAlreadySeen);
		const auto* State = FindBinding(Manager, Entity, Id);
		if (bAlreadySeen || !State)
		{
			return ENPCBackgroundStatus::Invalid;
		}
		R.SlotSerials.Add(State->SlotSerial);
	}
	if (Entities.Num() > B->Scheduler->GetSettings().MaxPendingRows - B->Scheduler->GetStats().PendingRows)
	{
		AddDeferred(Id, Entities.Num());
		return ENPCBackgroundStatus::Busy;
	}
	const float AgeMs = B->Scheduler->GetSettings().DefaultMaxAgeMs;
	if (AgeMs > 0 && FPlatformTime::Seconds() >= Now + AgeMs * .001)
	{
		AddDeferred(Id, Entities.Num());
		return ENPCBackgroundStatus::Expired;
	}
	const int32	  Stride = B->Scheduler->GetObservationSize();
	TArray<float> Observations;
	Observations.Init(std::numeric_limits<float>::quiet_NaN(), Entities.Num() * Stride);
	Fill(Observations);
	int32 Written = 0;
	for (int32 I = 0; I < Entities.Num(); ++I)
	{
		const auto Row = MakeArrayView(Observations).Slice(I * Stride, Stride);
		if (!Algo::AllOf(Row, [](float Value) { return FMath::IsFinite(Value); }))
		{
			auto& Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entities[I]);
			Schedule.NextDueTime = Now + InvalidRowRetrySeconds + (GetTypeHash(Entities[I].AsNumber()) % RetryJitterSteps) * InvalidRowJitterStepSeconds;
			++B->Counters.DroppedRows;
			continue;
		}
		R.Entities[Written] = R.Entities[I];
		R.SlotSerials[Written] = R.SlotSerials[I];
		if (Written != I)
		{
			FMemory::Memcpy(Observations.GetData() + Written * Stride, Row.GetData(), Stride * sizeof(float));
		}
		++Written;
	}
	if (Written == 0)
	{
		return ENPCBackgroundStatus::Invalid;
	}
	R.Entities.SetNum(Written, EAllowShrinking::No);
	R.SlotSerials.SetNum(Written, EAllowShrinking::No);
	FNPCBackgroundSubmitOptions Options;
	Options.ObservedAt = Now;
	const auto Status = B->Scheduler->Submit(MakeArrayView(Observations).Left(Written * Stride), Options, R.Handle);
	if (Status != ENPCBackgroundStatus::Pending)
	{
		AddDeferred(Id, Written);
		return Status;
	}
	for (auto Entity : R.Entities)
	{
		auto&		 Schedule = Manager.GetFragmentDataChecked<FScholaInferenceScheduleFragment>(Entity);
		const double Cutoff = Now + FNPCCohortScheduler::DueTimeToleranceSeconds;
		Schedule.NextDueTime = Cutoff + Schedule.PeriodSeconds
			- FMath::Fmod(FMath::Max(0.0, Cutoff - Schedule.NextDueTime), double(Schedule.PeriodSeconds));
	}
	B->Pending.Add(MoveTemp(R));
	return Status;
}
void FScholaMassInferenceBridge::Drain(FMassEntityManager& Manager, double Now, TArray<FMassEntityHandle>& Ready)
{
	Ready.Reset();
	if (BoundManager != &Manager || !FMath::IsFinite(Now))
	{
		return;
	}
	for (auto& Pair : Buckets)
	{
		auto&		B = Pair.Value;
		const float MaxAgeMs = B.Scheduler->GetSettings().DefaultMaxAgeMs;
		for (int32 P = B.Pending.Num() - 1; P >= 0; --P)
		{
			auto&				 R = B.Pending[P];
			FNPCBackgroundResult Result;
			const auto			 Status = B.Scheduler->Consume(R.Handle, Result);
			if (Status == ENPCBackgroundStatus::Pending)
			{
				continue;
			}
			const bool bUsable = Status == ENPCBackgroundStatus::Completed && !B.Scheduler->IsShuttingDown() && IsFresh(Now, R.ObsTime, MaxAgeMs);
			if (bUsable)
			{
				B.Failures = 0;
				B.RetryAt = 0;
			}
			else
			{
				BackOff(Pair.Key, Now);
			}
			for (int32 I = 0; I < R.Entities.Num(); ++I)
			{
				const auto Entity = R.Entities[I];
				auto*	   State = bUsable ? FindBinding(Manager, Entity, Pair.Key) : nullptr;
				if (!State || State->SlotSerial != R.SlotSerials[I] || uint64(R.Handle.Id) <= State->AppliedSerial)
				{
					++B.Counters.DroppedRows;
					continue;
				}
				auto& S = Slots[State->Slot];
				S.Action = MakeArrayView(Result.Actions).Slice(I * Result.ActionSize, Result.ActionSize);
				S.ActionObsTime = R.ObsTime;
				State->AppliedSerial = uint64(R.Handle.Id);
				ReadySlots[State->Slot] = true;
			}
			B.Pending.RemoveAtSwap(P, 1, EAllowShrinking::No);
		}
	}
	for (TConstSetBitIterator<> It(ReadySlots); It; ++It)
	{
		Ready.Add(Slots[It.GetIndex()].Entity);
	}
}
TConstArrayView<float> FScholaMassInferenceBridge::GetHeldAction(const FScholaInferenceStateFragment& State) const
{
	if (!Slots.IsValidIndex(State.Slot) || Slots[State.Slot].Serial != State.SlotSerial || State.AppliedSerial == 0)
	{
		return {};
	}
	return Slots[State.Slot].Action;
}
void FScholaMassInferenceBridge::Shutdown()
{
	for (const auto& Pair : Buckets)
	{
		Pair.Value.Scheduler->Close();
	}
	ReservedActionBytes = 0;
	BoundManager = nullptr;
	Buckets.Empty();
	Slots.Empty();
	ReadySlots.Empty();
}

TConstArrayView<float> FScholaMassInferenceBridge::GetFreshAction(const FScholaInferenceStateFragment& State, double Now)
{
	const auto Action = GetHeldAction(State);
	if (Action.IsEmpty())
	{
		return {};
	}
	const FSlot& Slot = Slots[State.Slot];
	auto&		 Bucket = Buckets.FindChecked(Slot.BucketId);
	if (IsFresh(Now, Slot.ActionObsTime, Bucket.Scheduler->GetSettings().DefaultMaxAgeMs))
	{
		return Action;
	}
	if (ReadySlots[State.Slot])
	{
		ReadySlots[State.Slot] = false;
		++Bucket.Counters.DroppedRows;
	}
	return {};
}

void FScholaMassInferenceBridge::MarkDelivered(const FScholaInferenceStateFragment& State)
{
	if (!Slots.IsValidIndex(State.Slot) || Slots[State.Slot].Serial != State.SlotSerial || !ReadySlots[State.Slot])
	{
		return;
	}
	ReadySlots[State.Slot] = false;
	++Buckets.FindChecked(Slots[State.Slot].BucketId).Counters.AppliedRows;
}
void FScholaMassInferenceBridge::AddDeferred(int32 Id, int64 Rows)
{
	if (auto* B = Buckets.Find(Id))
	{
		B->Counters.DeferredRows += Rows;
	}
}
int32 FScholaMassInferenceBridge::GetRowsPerFrame(int32 Id) const
{
	const auto* B = Buckets.Find(Id);
	return B ? B->RowsPerFrame : 1;
}
int32 FScholaMassInferenceBridge::GetGatherRows(int32 Id, double Now) const
{
	const auto* B = Buckets.Find(Id);
	// A retry farther ahead than the maximum backoff indicates a clock rollback.
	return B && B->Pending.IsEmpty() && (Now >= B->RetryAt || Now + MaxBucketRetrySeconds + RetryClockToleranceSeconds < B->RetryAt) ? B->RowsPerFrame : 0;
}

bool FScholaMassInferenceBridge::CanBind(int32 Id, int32 Count) const
{
	const auto* B = Buckets.Find(Id);
	return B && Count > 0 && Count <= MaxBindings - Slots.Num()
		&& Count <= (MaxActionBytes - ReservedActionBytes) / (int64(B->Scheduler->GetActionSize()) * sizeof(float));
}

void FScholaMassInferenceBridge::BackOff(int32 Id, double Now)
{
	auto& B = Buckets.FindChecked(Id);
	B.Failures = FMath::Min(B.Failures + 1, MaxBucketRetryExponent + 1);
	const uint32 Jitter = HashCombine(PointerHash(this), HashCombine(GetTypeHash(Id), GetTypeHash(Now)));
	B.RetryAt = Now + InitialBucketRetrySeconds * (1 << (B.Failures - 1)) * (1.0 + double(Jitter % RetryJitterSteps) / RetryJitterSteps);
}

FScholaMassBucketCounters FScholaMassInferenceBridge::GetBucketCounters(int32 Id) const
{
	const auto* B = Buckets.Find(Id);
	return B ? B->Counters : FScholaMassBucketCounters();
}
