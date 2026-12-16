// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#pragma once
#include "ScholaInferenceFragments.h"
#include "Containers/SparseArray.h"
#include "Containers/BitArray.h"
#include "Misc/Optional.h"
#include "Inference/BackgroundInferenceScheduler.h"
#include "Inference/CohortScheduler.h"
#include "Mass/EntityHandle.h"

class FNPCCohortScheduler;
struct FMassEntityManager;
struct FInteractionDefinition;
class UNPCBackgroundBackendProvider;

/** Cumulative per-bucket counters kept by the bridge (game-thread transport side). */
struct FScholaMassBucketCounters
{
	/** Due rows not submitted: over the per-frame cap, or in a submission the scheduler refused. */
	int64 DeferredRows = 0;
	/** Completed rows discarded before or at apply (too old, superseded, or entity gone). */
	int64 DroppedRows = 0;
	/** Rows passed to ApplyActions. */
	int64 AppliedRows = 0;
	int32 Agents = 0;
};

/** Standalone-manager-testable, world-local transport and held-action table.
 * Call from ordered Mass processors; never accesses Actors or UObjects.
 */
class SCHOLAMASS_API FScholaMassInferenceBridge
{
public:
	FScholaMassInferenceBridge();
	~FScholaMassInferenceBridge();
	FScholaMassInferenceBridge(const FScholaMassInferenceBridge&) = delete;
	FScholaMassInferenceBridge& operator=(const FScholaMassInferenceBridge&) = delete;
	int32						AcquireBucket(UNPCBackgroundBackendProvider& Provider, const FInteractionDefinition& Definition,
		const FNPCBackgroundSchedulerSettings& Settings, FString& OutError, const FString& Variant,
		int32 RowsPerFrame, int32 ExpectedObservations, int32 ExpectedActions);
	void						AddBucket(int32 Id, TSharedRef<FNPCBackgroundScheduler, ESPMode::ThreadSafe> Scheduler, int32 RowsPerFrame = 0);
	bool						InitializeSlot(FMassEntityManager& Manager, FMassEntityHandle Entity, int32 BucketId, FScholaInferenceScheduleFragment& Schedule,
		FScholaInferenceStateFragment& State, double Now, TOptional<ENPCPhaseLayout> Layout = {});
	void						ReleaseSlot(FMassEntityHandle Entity, FScholaInferenceStateFragment& State);
	ENPCBackgroundStatus		Submit(int32 BucketId, FMassEntityManager& Manager, TConstArrayView<FMassEntityHandle> Entities,
		TFunctionRef<void(TArrayView<float>)> Fill, double Now);
	/** Collects completed actions; results older than the bucket age limit are dropped. */
	void													 Drain(FMassEntityManager& Manager, double Now, TArray<FMassEntityHandle>& Ready);
	void													 MarkDelivered(const FScholaInferenceStateFragment& State);
	TConstArrayView<float>									 GetHeldAction(const FScholaInferenceStateFragment& State) const;
	TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> GetScheduler(int32 Id) const;
	void													 Shutdown();
	/** Cap set by a policy (normally half its queue), else the scheduler's pending-row limit (largest submission that can fit). */
	int32					  GetRowsPerFrame(int32 Id) const;
	int32					  GetGatherRows(int32 Id, double Now) const;
	int32					  GetMaxBindings() const { return MaxBindings; }
	bool					  CanBind(int32 Id, int32 Count) const;
	void					  BackOff(int32 Id, double Now);
	void					  AddDeferred(int32 Id, int64 Rows);
	FScholaMassBucketCounters GetBucketCounters(int32 Id) const;

	TConstArrayView<float> GetFreshAction(const FScholaInferenceStateFragment& State, double Now);

private:
	struct FSlot
	{
		FMassEntityHandle Entity;
		uint64			  Serial = 0;
		int32			  BucketId = INDEX_NONE, Phase = 0;
		float			  Period = FScholaInferenceScheduleFragment::DefaultPeriodSeconds;
		ENPCPhaseLayout	  Layout = ENPCPhaseLayout::ModelAware;
		TArray<float>	  Action;
		double			  ActionObsTime = 0;
	};
	struct FRequest
	{
		FNPCBackgroundRequest	  Handle;
		TArray<FMassEntityHandle> Entities;
		TArray<uint64>			  SlotSerials;
		double					  ObsTime = 0;
	};
	struct FBucket
	{
		TSharedPtr<FNPCBackgroundScheduler, ESPMode::ThreadSafe> Scheduler;
		TUniquePtr<FNPCCohortScheduler>							 Cohorts;
		FString													 Key;
		TArray<FRequest>										 Pending;
		FScholaMassBucketCounters								 Counters;
		int32													 RowsPerFrame = 0;
		int32													 Failures = 0;
		double													 RetryAt = 0;
	};
	const int32					   MaxBindings;
	const int64					   MaxActionBytes;
	int64						   ReservedActionBytes = 0;
	const FMassEntityManager*	   BoundManager = nullptr;
	int32						   NextId = 0;
	TMap<int32, FBucket>		   Buckets;
	TSparseArray<FSlot>			   Slots;
	TBitArray<>					   ReadySlots;
	FScholaInferenceStateFragment* FindBinding(FMassEntityManager& Manager, FMassEntityHandle Entity, int32 Id) const;
};
