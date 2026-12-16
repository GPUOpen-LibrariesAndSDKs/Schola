// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "ScholaMassInferenceProcessors.h"
#include "ScholaMassCohortScheduler.h"
#include "ScholaMassInferenceSubsystem.h"
#include "MassExecutionContext.h"
#include "MassEntityManager.h"
#include "MassEntityUtils.h"
#include "MassSignalSubsystem.h"
#include "Misc/ScopeLock.h"
#include "ProfilingDebugging/CpuProfilerTrace.h"

UScholaMassGatherProcessor::UScholaMassGatherProcessor()
	: Query(*this)
{
	bRequiresGameThreadExecution = false;
	ExecutionOrder.ExecuteInGroup = TEXT("ScholaInference.Gather");
	ExecutionOrder.ExecuteAfter.Add(TEXT("ScholaInference.Apply"));
}

void UScholaMassGatherProcessor::ConfigureQueries(const TSharedRef<FMassEntityManager>&)
{
	Query.AddRequirement<FScholaInferenceScheduleFragment>(EMassFragmentAccess::ReadWrite);
	Query.AddRequirement<FScholaInferenceStateFragment>(EMassFragmentAccess::ReadWrite);
	Query.AddConstSharedRequirement<FScholaInferenceBucketFragment>();
	Query.AddSubsystemRequirement<UScholaMassInferenceSubsystem>(EMassFragmentAccess::ReadWrite);
	ConfigureObservationRequirements(Query);
}

void UScholaMassGatherProcessor::Execute(FMassEntityManager& Manager, FMassExecutionContext& Context)
{
	UScholaMassInferenceSubsystem* Subsystem = Context.GetWorld()->GetSubsystem<UScholaMassInferenceSubsystem>();
	if (!Subsystem)
	{
		return;
	}
	FScopeLock					Lock(&Subsystem->Mutex);
	FScholaMassInferenceBridge& Bridge = Subsystem->Bridge;
	const double				Now = FPlatformTime::Seconds();

	struct FDue
	{
		double Time;
		int32  Chunk;
		int32  Index;
	};
	struct FChunkRows
	{
		TConstArrayView<FMassEntityHandle> Entities;
		int32							   Bucket;
		TArray<int32>					   Indices;
		int32							   Offset = 0;
	};
	// Mass defers structural edits until processing finishes, so these entity views stay valid for this pass.
	TArray<FChunkRows>		  Chunks;
	const int32				  FrameLimit = FMath::Min(GlobalMaxRowsPerFrame > 0 ? GlobalMaxRowsPerFrame : DefaultGlobalRowsPerFrame, Bridge.GetMaxBindings());
	const auto				  NewestFirst = [](const FDue& A, const FDue& B) { return A.Time > B.Time; };
	TMap<int32, TArray<FDue>> Candidates;
	Query.ForEachEntityChunk(Context, [&](FMassExecutionContext& Chunk) {
		const auto& Bucket = Chunk.GetConstSharedFragment<FScholaInferenceBucketFragment>();
		if (Bucket.Adapter != GetAdapter())
		{
			return;
		}
		const int32 BucketId = Bucket.BucketId;
		const int32 Cap = FMath::Min(FrameLimit, Bridge.GetGatherRows(BucketId, Now));
		if (Cap == 0)
		{
			return;
		}
		const int32 ChunkIndex = Chunks.Add({ Chunk.GetEntities(), BucketId });
		auto&		Due = Candidates.FindOrAdd(BucketId);
		auto		Schedules = Chunk.GetMutableFragmentView<FScholaInferenceScheduleFragment>();
		auto		States = Chunk.GetMutableFragmentView<FScholaInferenceStateFragment>();
		for (int32 I = 0; I < Chunk.GetNumEntities(); ++I)
		{
			const auto Entity = Chunk.GetEntity(I);
			if (!Bridge.InitializeSlot(Manager, Entity, BucketId, Schedules[I], States[I], Now, PhaseLayout)
				|| Now + FNPCCohortScheduler::DueTimeToleranceSeconds < Schedules[I].NextDueTime)
			{
				continue;
			}
			const FDue Row{ Schedules[I].NextDueTime, ChunkIndex, I };
			if (Due.Num() == Cap)
			{
				Bridge.AddDeferred(BucketId, 1);
				if (Row.Time >= Due.HeapTop().Time)
				{
					continue;
				}
				Due.HeapPopDiscard(NewestFirst, EAllowShrinking::No);
			}
			Due.HeapPush(Row, NewestFirst);
		}
	});

	TArray<FDue> AllDue;
	for (auto& Pair : Candidates)
	{
		AllDue.Append(MoveTemp(Pair.Value));
	}
	if (AllDue.Num() > FrameLimit)
	{
		AllDue.Sort([](const FDue& A, const FDue& B) { return A.Time < B.Time; });
		while (AllDue.Num() > FrameLimit)
		{
			Bridge.AddDeferred(Chunks[AllDue.Pop(EAllowShrinking::No).Chunk].Bucket, 1);
		}
	}
	for (const FDue& Due : AllDue)
	{
		Chunks[Due.Chunk].Indices.Add(Due.Index);
	}

	struct FBatch
	{
		TArray<FMassEntityHandle>				   Entities;
		TMap<FMassEntityHandle, const FChunkRows*> RowsByChunk;
	};
	TMap<int32, FBatch> Batches;
	for (auto& Chunk : Chunks)
	{
		if (Chunk.Indices.IsEmpty())
		{
			continue;
		}
		auto& Batch = Batches.FindOrAdd(Chunk.Bucket);
		Chunk.Offset = Batch.Entities.Num();
		Chunk.Indices.Sort();
		for (int32 Index : Chunk.Indices)
		{
			Batch.Entities.Add(Chunk.Entities[Index]);
		}
		Batch.RowsByChunk.Add(Chunk.Entities[0], &Chunk);
	}

	for (const auto& Pair : Batches)
	{
		const auto& Batch = Pair.Value;
		const int32 RowSize = Bridge.GetScheduler(Pair.Key)->GetObservationSize();
		TRACE_CPUPROFILER_EVENT_SCOPE_STR("Schola.Bg.Mass.Submit");
		const auto Fill = [&](TArrayView<float> Rows) {
			const auto FillChunk = [&](FMassExecutionContext& Chunk) {
				if (const auto* Block = Batch.RowsByChunk.FindRef(Chunk.GetEntity(0)))
				{
					WriteObservations(Chunk, FScholaMassObservationRows(Block->Indices, Rows.Slice(Block->Offset * RowSize, Block->Indices.Num() * RowSize), RowSize));
				}
			};
			const bool bParallel = Batch.Entities.Num() >= ParallelGatherMinEntities;
			if (!Context.GetEntityCollection().IsEmpty())
			{
				// Explicit input collections can split a physical chunk. Keep the caller's ranges.
				if (bParallel)
				{
					Query.ParallelForEachEntityChunk(Context, FillChunk);
				}
				else
				{
					Query.ForEachEntityChunk(Context, FillChunk);
				}
				return;
			}

			TArray<FMassArchetypeEntityCollection> Heads, Collections;
			TArray<FMassEntityHandle>			   ChunkHeads;
			Batch.RowsByChunk.GenerateKeyArray(ChunkHeads);
			UE::Mass::Utils::CreateEntityCollections(Manager, ChunkHeads, FMassArchetypeEntityCollection::NoDuplicates, Heads);
			for (const auto& Collection : Heads)
			{
				// A zero length keeps the full chunk available to callbacks while Indices
				// selects just the admitted entities.
				FMassArchetypeEntityCollection::FEntityRangeArray Ranges(Collection.GetRanges());
				for (auto& Range : Ranges)
				{
					check(Range.SubchunkStart == 0);
					Range.Length = 0;
				}
				Collections.Emplace(Collection.GetArchetype(), MoveTemp(Ranges));
			}
			if (bParallel)
			{
				Query.ParallelForEachEntityChunkInCollection(Collections, Context, FillChunk);
			}
			else
			{
				Query.ForEachEntityChunkInCollections(Collections, Context, FillChunk);
			}
		};
		if (Bridge.Submit(Pair.Key, Manager, Batch.Entities, Fill, Now) != ENPCBackgroundStatus::Pending)
		{
			Bridge.BackOff(Pair.Key, FPlatformTime::Seconds());
		}
	}
}

UScholaMassApplyProcessor::UScholaMassApplyProcessor()
	: Query(*this)
{
	bRequiresGameThreadExecution = false;
	ExecutionOrder.ExecuteInGroup = TEXT("ScholaInference.Apply");
}

void UScholaMassApplyProcessor::ConfigureQueries(const TSharedRef<FMassEntityManager>&)
{
	Query.AddRequirement<FScholaInferenceStateFragment>(EMassFragmentAccess::ReadWrite);
	Query.AddConstSharedRequirement<FScholaInferenceBucketFragment>();
	Query.AddSubsystemRequirement<UScholaMassInferenceSubsystem>(EMassFragmentAccess::ReadWrite);
	Query.AddSubsystemRequirement<UMassSignalSubsystem>(EMassFragmentAccess::ReadWrite);
	ConfigureActionRequirements(Query);
}

void UScholaMassApplyProcessor::Execute(FMassEntityManager& Manager, FMassExecutionContext& Context)
{
	UScholaMassInferenceSubsystem* Subsystem = Context.GetWorld()->GetSubsystem<UScholaMassInferenceSubsystem>();
	if (!Subsystem)
	{
		return;
	}
	FScopeLock Lock(&Subsystem->Mutex);
	TRACE_CPUPROFILER_EVENT_SCOPE_STR("Schola.Bg.Mass.Apply");
	FScholaMassInferenceBridge& Bridge = Subsystem->Bridge;
	TArray<FMassEntityHandle>	Ready;
	Bridge.Drain(Manager, FPlatformTime::Seconds(), Ready);
	TArray<FMassArchetypeEntityCollection> Collections;
	UE::Mass::Utils::CreateEntityCollections(Manager, Ready, FMassArchetypeEntityCollection::NoDuplicates, Collections);

	TArray<int32> Indices;
	TArray<float> Rows;
	for (const FMassArchetypeEntityCollection& Collection : Collections)
	{
		Query.ForEachEntityChunk(Collection, Context, [&](FMassExecutionContext& Chunk) {
			const auto& Bucket = Chunk.GetConstSharedFragment<FScholaInferenceBucketFragment>();
			if (Bucket.Adapter != GetAdapter())
			{
				return;
			}
			Indices.Reset();
			Rows.Reset();
			const double										 Now = FPlatformTime::Seconds();
			const TConstArrayView<FScholaInferenceStateFragment> States = Chunk.GetFragmentView<FScholaInferenceStateFragment>();
			int32												 RowSize = 0;
			for (int32 I = 0; I < Chunk.GetNumEntities(); ++I)
			{
				const TConstArrayView<float> Action = Bridge.GetFreshAction(States[I], Now);
				if (!Action.IsEmpty())
				{
					Indices.Add(I);
					Rows.Append(Action.GetData(), Action.Num());
					RowSize = Action.Num();
				}
			}
			if (Indices.IsEmpty())
			{
				return;
			}

			ApplyActions(Chunk, FScholaMassActionRows(Indices, Rows, RowSize));
			for (int32 I : Indices)
			{
				Bridge.MarkDelivered(States[I]);
			}
			if (!ActionReadySignal.IsNone())
			{
				TArray<FMassEntityHandle> Signals;
				for (int32 I : Indices)
				{
					Signals.Add(Chunk.GetEntity(I));
				}
				Chunk.GetMutableSubsystemChecked<UMassSignalSubsystem>().SignalEntitiesDeferred(Chunk, ActionReadySignal, Signals);
			}
		});
	}
}

UScholaMassScheduleObserver::UScholaMassScheduleObserver()
	: BindQuery(*this)
	, ReleaseQuery(*this)
{
	ObservedTypes = {
		FScholaInferenceStateFragment::StaticStruct(),
		FScholaInferenceScheduleFragment::StaticStruct(),
		FScholaInferenceBucketFragment::StaticStruct()
	};
	ObservedOperations = EMassObservedOperationFlags::All;
	bRequiresGameThreadExecution = false;
}

void UScholaMassScheduleObserver::ConfigureQueries(const TSharedRef<FMassEntityManager>&)
{
	BindQuery.AddRequirement<FScholaInferenceStateFragment>(EMassFragmentAccess::ReadWrite);
	BindQuery.AddRequirement<FScholaInferenceScheduleFragment>(EMassFragmentAccess::ReadWrite);
	BindQuery.AddConstSharedRequirement<FScholaInferenceBucketFragment>();
	BindQuery.AddSubsystemRequirement<UScholaMassInferenceSubsystem>(EMassFragmentAccess::ReadWrite);
	ReleaseQuery.AddRequirement<FScholaInferenceStateFragment>(EMassFragmentAccess::ReadWrite);
	ReleaseQuery.AddSubsystemRequirement<UScholaMassInferenceSubsystem>(EMassFragmentAccess::ReadWrite);
}

void UScholaMassScheduleObserver::Execute(FMassEntityManager& Manager, FMassExecutionContext& Context)
{
	UScholaMassInferenceSubsystem* Subsystem = Context.GetWorld() ? Context.GetWorld()->GetSubsystem<UScholaMassInferenceSubsystem>() : nullptr;
	if (!Subsystem)
	{
		return;
	}

	FScopeLock					 Lock(&Subsystem->Mutex);
	const EMassObservedOperation Operation = Context.GetAuxData().Get<FMassObserverExecutionContext>().GetOperationType();
	if (Operation == EMassObservedOperation::RemoveElement || Operation == EMassObservedOperation::DestroyEntity)
	{
		ReleaseQuery.ForEachEntityChunk(Context, [&](FMassExecutionContext& Chunk) {
			auto States = Chunk.GetMutableFragmentView<FScholaInferenceStateFragment>();
			for (int32 I = 0; I < States.Num(); ++I)
			{
				Subsystem->Bridge.ReleaseSlot(Chunk.GetEntity(I), States[I]);
			}
		});
		return;
	}

	BindQuery.ForEachEntityChunk(Context, [&](FMassExecutionContext& Chunk) {
		auto		 States = Chunk.GetMutableFragmentView<FScholaInferenceStateFragment>();
		auto		 Schedules = Chunk.GetMutableFragmentView<FScholaInferenceScheduleFragment>();
		const int32	 BucketId = Chunk.GetConstSharedFragment<FScholaInferenceBucketFragment>().BucketId;
		const double Now = FPlatformTime::Seconds();
		for (int32 I = 0; I < Chunk.GetNumEntities(); ++I)
		{
			Subsystem->Bridge.InitializeSlot(Manager, Chunk.GetEntity(I), BucketId, Schedules[I], States[I], Now);
		}
	});
}
