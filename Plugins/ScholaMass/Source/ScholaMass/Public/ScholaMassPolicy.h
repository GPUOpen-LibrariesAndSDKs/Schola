// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Mass/EntityHandle.h"
#include "UObject/WeakObjectPtrTemplates.h"
#include "Common/InteractionDefinition.h"
#include "Inference/BackgroundInferenceTypes.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "ScholaMassPolicy.generated.h"

class UNNEModelData;
class UNPCBackgroundBackendProvider;
class UScholaMassInferenceSubsystem;
struct FMassEntityManager;
struct FMassEntityView;
struct FScholaInferenceStateFragment;

/**
 * @brief Everything needed to run one model for a Mass crowd.
 *
 * Only Model (or Provider) is required. Observation and action sizes come from the model,
 * and queue limits come from ExpectedAgents x DecisionHz.
 */
USTRUCT(BlueprintType)
struct SCHOLAMASS_API FScholaMassPolicyConfig
{
	GENERATED_BODY()

	/** @brief Model run by the NNE ONNX Runtime CPU backend. Ignored when Provider is set. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass")
	TObjectPtr<UNNEModelData> Model;

	/** @brief Decisions per agent per second. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 0.01, ClampMax = 1000))
	float DecisionHz = 10.f;

	/** @brief Crowd size used to size the queue. 0 uses the scheduler default (4,096 pending rows). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 0))
	int32 ExpectedAgents = 0;

	/** @brief Floats each agent writes per observation. When nonzero, CreatePolicy fails if the model disagrees. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 0))
	int32 ExpectedObservationSize = 0;

	/** @brief Floats each agent reads per action. When nonzero, CreatePolicy fails if the model disagrees. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 0))
	int32 ExpectedActionSize = 0;

	/** @brief Inference worker threads. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 1, ClampMax = 64))
	int32 WorkerCount = 2;

	/** @brief Largest number of rows per model call. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 1))
	int32 MaxBatchSize = 64;

	/** @brief Actions older than this are discarded instead of applied. Also sizes the queue. 0 disables the limit. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass", meta = (ClampMin = 0))
	float MaxActionAgeMs = 100.f;

	/** @brief Queue limit override. 0 derives it from half of MaxActionAgeMs of target work. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass|Advanced", meta = (ClampMin = 0))
	int32 MaxPendingRows = 0;

	/** @brief Pending tensor budget in bytes. Zero uses the scheduler default (8 MiB). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass|Advanced", meta = (ClampMin = 0, Units = "Bytes"))
	int64 MaxPendingBytes = 0;

	/** @brief Per-frame submission override. 0 admits up to half the queue each frame. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass|Advanced", meta = (ClampMin = 0))
	int32 MaxRowsPerFrame = 0;

	/** @brief Any background backend provider. Replaces Model when set. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Instanced, Category = "Schola|Mass|Advanced")
	TObjectPtr<UNPCBackgroundBackendProvider> Provider;

	/** @brief Observation and action spaces. An empty definition uses the model's flat tensor widths. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Mass|Advanced")
	FInteractionDefinition Definition;
};

/** Reusable host-project asset. Pass Config to the world subsystem for each crowd. */
UCLASS(BlueprintType)
class SCHOLAMASS_API UScholaMassPolicyAsset : public UDataAsset
{
	GENERATED_BODY()
public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	FScholaMassPolicyConfig Config;
};

/** Basic crowd and scheduler counters. */
USTRUCT(BlueprintType)
struct SCHOLAMASS_API FScholaMassPolicyStats
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	int32 Agents = 0;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	int32 MaxRowsPerFrame = 0;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	int64 Decisions = 0;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	int64 Deferred = 0;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	int64 Stale = 0;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Mass")
	FNPCBackgroundStats Scheduler;
};

/**
 * @brief One model shared by a Mass crowd, created by UScholaMassInferenceSubsystem::CreatePolicy.
 *
 * Copyable. The inference subsystem owns the underlying bucket and releases it when the world ends.
 * Blueprints read it through UScholaMassPolicyLibrary.
 */
USTRUCT(BlueprintType)
struct SCHOLAMASS_API FScholaMassPolicy
{
	GENERATED_BODY()

public:
	bool IsValid() const;

	/**
	 * @brief Creates Count entities bound to this policy. Game thread.
	 *
	 * The entities get Fragments plus the ScholaMass schedule, state and bucket fragments.
	 * Initialize runs for each entity before ScholaMass binds it, so fragments it fills are
	 * visible to the first gather.
	 *
	 * @param[in] Manager The Mass entity manager for this policy's world.
	 * @param[in] Fragments The game's own fragment types.
	 * @param[in] Count Number of entities to create.
	 * @param[in,out] OutEntities The new entity handles are appended.
	 * @param[in] Initialize Per-entity setup, called with each new entity and its index from 0 to Count - 1.
	 */
	void BatchCreateEntities(FMassEntityManager& Manager, TConstArrayView<const UScriptStruct*> Fragments, int32 Count,
		TArray<FMassEntityHandle>& OutEntities, TFunctionRef<void(const FMassEntityView&, int32)> Initialize) const;

	/** @brief Bucket id stored in the entities' FScholaInferenceBucketFragment. */
	int32 GetBucketId() const { return BucketId; }

	/** @brief Decision period stored in each entity's FScholaInferenceScheduleFragment. */
	float GetPeriodSeconds() const { return PeriodSeconds; }

	int32 GetObservationSize() const { return ObservationSize; }
	int32 GetActionSize() const { return ActionSize; }
	int32 GetMaxRowsPerFrame() const { return MaxRowsPerFrame; }
	float GetMaxActionAgeMs() const { return MaxActionAgeMs; }

	/** @brief Settings used by the scheduler. */
	const FNPCBackgroundSchedulerSettings& GetSettings() const { return Settings; }

	/** @brief Cumulative snapshot. Call on the game thread, or anywhere outside Mass processing. */
	FScholaMassPolicyStats GetStats() const;

	/**
	 * @brief Invalidates an agent's queued or in-flight result and forgets its held action.
	 *
	 * The gather processor binds the agent again the next time it is due, so use this when an
	 * outstanding decision no longer applies (the agent left the crowd, or the question changed).
	 * The entity must belong to this policy and its world. Call on the game thread, outside Mass processing.
	 */
	void ReleaseSlot(FMassEntityManager& Manager, FMassEntityHandle Entity) const;

private:
	friend class UScholaMassInferenceSubsystem;
	TWeakObjectPtr<UScholaMassInferenceSubsystem> Subsystem;
	int32										  BucketId = INDEX_NONE;
	float										  PeriodSeconds = 0;
	float										  MaxActionAgeMs = 0;
	int32										  ObservationSize = 0;
	int32										  ActionSize = 0;
	int32										  MaxRowsPerFrame = 0;
	FNPCBackgroundSchedulerSettings				  Settings;
};

/** @brief Blueprint access to ScholaMass policies and their statistics. */
UCLASS()
class SCHOLAMASS_API UScholaMassPolicyLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** @brief True for a policy returned by a successful CreatePolicy whose world is still alive. */
	UFUNCTION(BlueprintPure, Category = "Schola|Mass", meta = (DisplayName = "Is Valid (Policy)"))
	static bool IsPolicyValid(const FScholaMassPolicy& Policy) { return Policy.IsValid(); }

	/** @brief Decisions per agent per second. */
	UFUNCTION(BlueprintPure, Category = "Schola|Mass")
	static float GetDecisionHz(const FScholaMassPolicy& Policy);

	/** @brief Cumulative crowd and scheduler counters. */
	UFUNCTION(BlueprintCallable, Category = "Schola|Mass")
	static FScholaMassPolicyStats GetPolicyStats(const FScholaMassPolicy& Policy) { return Policy.GetStats(); }
};
