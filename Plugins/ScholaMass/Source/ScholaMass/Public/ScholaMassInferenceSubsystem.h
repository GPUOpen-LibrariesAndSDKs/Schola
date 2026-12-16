// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "MassSubsystemBase.h"
#include "Mass/ExternalSubsystemTraits.h"
#include "ScholaMassInferenceBridge.h"
#include "ScholaMassPolicy.h"
#include "ScholaMassInferenceSubsystem.generated.h"

class UMassProcessor;

/**
 * @brief Runs background inference for Mass entities in one world.
 *
 * Create a policy per model with CreatePolicy, spawn entities with FScholaMassPolicy::BatchCreateEntities,
 * and run subclasses of UScholaMassGatherProcessor and UScholaMassApplyProcessor each frame.
 */
UCLASS()
class SCHOLAMASS_API UScholaMassInferenceSubsystem : public UMassSubsystemBase
{
	GENERATED_BODY()

public:
	/**
	 * @brief Creates (or joins) the background bucket for a model and sizes its queue from the crowd. Game thread.
	 * @param[in] Config The model, decision rate and crowd size.
	 * @param[out] OutError Why creation failed; empty on success.
	 * @return The policy; invalid on failure.
	 */
	UFUNCTION(BlueprintCallable, Category = "Schola|Mass")
	FScholaMassPolicy CreatePolicy(const FScholaMassPolicyConfig& Config, FString& OutError);

	/** @brief Cumulative counters for a policy. FScholaMassPolicy::GetStats is the usual entry point. */
	UFUNCTION(BlueprintCallable, Category = "Schola|Mass")
	FScholaMassPolicyStats GetPolicyStats(const FScholaMassPolicy& Policy);

	/**
	 * @brief Low-level: acquires a bucket with explicit spaces and scheduler settings. Game thread.
	 *
	 * Settings.DefaultMaxAgeMs is the action age limit. Entities need the schedule, state and bucket fragments.
	 *
	 * @return The bucket id for FScholaInferenceBucketFragment, or INDEX_NONE with OutError set.
	 */
	int32 AcquireBucket(UNPCBackgroundBackendProvider& Provider, const FInteractionDefinition& Definition,
		const FNPCBackgroundSchedulerSettings& Settings, FString& OutError, int32 RowsPerFrame = 0, int32 ExpectedObservations = 0, int32 ExpectedActions = 0, const UScholaMassAgentAdapter* Adapter = nullptr);

	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;

private:
	friend class UScholaMassInferenceTrait;
	friend class UScholaMassGatherProcessor;
	friend class UScholaMassApplyProcessor;
	friend class UScholaMassScheduleObserver;
	friend struct FScholaMassTestAccess;
	friend struct FScholaMassPolicy;

	bool			  OwnsManager(const FMassEntityManager& Manager) const;
	FScholaMassPolicy CreatePolicyInternal(const FScholaMassPolicyConfig& Config, FString& OutError, const UScholaMassAgentAdapter* Adapter);
	FScholaMassPolicy CreateTraitPolicy(const FScholaMassPolicyConfig& Config, UScholaMassAgentAdapter& Adapter, FString& OutError);

	UPROPERTY(Transient)
	TArray<TObjectPtr<UMassProcessor>> AdapterProcessors;

	TSet<const UScholaMassAgentAdapter*> RegisteredAdapters;

	/** @brief Guards Bridge. Fill callbacks may run in parallel and must not enter Bridge. */
	FCriticalSection Mutex;
	TAtomic<bool>	 bInitialized{ false };

	/** @brief Transport between Mass entities and the background schedulers. */
	FScholaMassInferenceBridge Bridge;
};

template <>
struct TMassExternalSubsystemTraits<UScholaMassInferenceSubsystem>
{
	enum
	{
		GameThreadOnly = false,
		ThreadSafeWrite = false
	};
};
