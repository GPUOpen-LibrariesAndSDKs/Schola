// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "BackgroundInferenceTypes.generated.h"

/** Outcome of a Background request or submission. Every accepted request reaches exactly one terminal status. */
UENUM(BlueprintType)
enum class ENPCBackgroundStatus : uint8
{
	/** Unknown, already-consumed, or stale handle; or a malformed submission (nothing retained). */
	Invalid,
	/** Submission rejected by admission bounds (rows, bytes, or shutdown); nothing retained. Retry later. */
	Busy,
	/** Accepted and not yet terminal. */
	Pending,
	/** All rows inferred; actions available once. */
	Completed,
	/** A backend call containing at least one row failed. No actions are delivered. */
	Failed,
	/** Exceeded its maximum age before or during execution. No actions are delivered. */
	Expired
};

/** Opaque handle to one submitted Background request. Zero is never a valid handle. */
USTRUCT(BlueprintType)
struct SCHOLAINFERENCEUTILS_API FNPCBackgroundRequest
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 Id = 0;

	bool IsSet() const { return Id != 0; }
	bool operator==(const FNPCBackgroundRequest& Other) const { return Id == Other.Id; }
};

/** Scheduler configuration. */
USTRUCT(BlueprintType)
struct SCHOLAINFERENCEUTILS_API FNPCBackgroundSchedulerSettings
{
	GENERATED_BODY()

	static constexpr int32 MaxWorkersPerBucket = 64;
	static constexpr int32 DefaultPendingRows = 4096;
	static constexpr int64 DefaultPendingBytes = 8ll * 1024 * 1024;

	/** Maximum concurrent inference jobs. Each job has a separate model context. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference", meta = (ClampMin = 1, ClampMax = 64))
	int32 WorkerCount = 2;

	/** Largest rows per backend call (also limited by the backend). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference", meta = (ClampMin = 1))
	int32 MaxBatchSize = 64;

	/** Cap on accepted rows not yet consumed or released (pending, executing, or completed). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference", meta = (ClampMin = 1))
	int32 MaxPendingRows = DefaultPendingRows;

	/** Cap on observation + action bytes held by accepted, unreleased requests. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference", meta = (ClampMin = 1))
	int64 MaxPendingBytes = DefaultPendingBytes;

	/** Default request age limit from submission; rows older than this are expired. 0 = no limit. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|Inference", meta = (ClampMin = 0))
	float DefaultMaxAgeMs = 0.0f;
};

/** Basic counters for admission, inference, and backpressure. */
USTRUCT(BlueprintType)
struct SCHOLAINFERENCEUTILS_API FNPCBackgroundStats
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 AcceptedRows = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 CompletedRows = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 BusyRejections = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 InvalidSubmissions = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 FailedRows = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 ExpiredRows = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 BackendCalls = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int64 BackendRows = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Schola|Inference")
	int32 PendingRows = 0;
};
