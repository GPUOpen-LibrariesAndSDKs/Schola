// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "Components/ActorComponent.h"
#include "CoreMinimal.h"

#include "MjcfActuatorComponent.generated.h"

class UMjcfJointComponent;

/**
 * One MuJoCo actuator on a joint. The force it applies along the joint is
 * Gear * (Gain * control + Bias.X + Bias.Y * Gear * position + Bias.Z * Gear * velocity), which covers MuJoCo's motor
 * (only Gain), position (Bias.Y = -Gain), and velocity (Bias.Z = -Gain) actuators.
 */
USTRUCT(BlueprintType)
struct SCHOLAMJCF_API FMjcfImportedActuator
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FName Name;

	/** The name of the joint it drives. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FName Joint;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Gear = 1;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Gain = 1;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FVector Bias = FVector::ZeroVector;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	bool bControlLimited = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FVector2D ControlRange = FVector2D::ZeroVector;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	bool bForceLimited = false;

	/** The least and greatest force the actuator itself can apply, before Gear. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FVector2D ForceRange = FVector2D::ZeroVector;

	/** Whether the actuator applies a force that doesn't depend on the joint's position or velocity, as a motor does. */
	bool IsMotor() const { return Bias.Y == 0 && Bias.Z == 0; }
};

/**
 * The actuators of a model imported from an MJCF file. Call SetControl to drive them, as writing to MuJoCo's ctrl does.
 *
 * Until its control is first set, a position actuator holds its joint where it started, and a motor does the same with a
 * position controller of its own, so that a robot doesn't collapse when the level starts.
 */
UCLASS(ClassGroup = (Schola), meta = (BlueprintSpawnableComponent))
class SCHOLAMJCF_API UMjcfActuatorComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	TArray<FMjcfImportedActuator> Actuators;

	/**
	 * How quickly a motor that hasn't been given a control yet pulls its joint back to where it started, as the frequency in
	 * hertz at which the joint would swing if the controller had no damping. Higher holds more firmly.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "MuJoCo", meta = (ClampMin = "0.0"))
	double HoldFrequency = 10;

	UFUNCTION(BlueprintPure, Category = "MuJoCo")
	TArray<FName> GetActuatorNames() const;

	/** Sets an actuator's control, limited to its control range. Logs a warning if there is no actuator called ActuatorName. */
	UFUNCTION(BlueprintCallable, Category = "MuJoCo")
	void SetControl(FName ActuatorName, double Value);

	/** Returns the actuator's control, or 0 if there is no actuator called ActuatorName. */
	UFUNCTION(BlueprintPure, Category = "MuJoCo")
	double GetControl(FName ActuatorName) const;

	/** Enables or disables actuator forces without changing the controls or the joints' passive properties. */
	void SetActuationEnabled(bool bEnabled);

	virtual void BeginPlay() override;

private:
	/** What an actuator is doing while playing. Entries match Actuators. */
	struct FState
	{
		TWeakObjectPtr<UMjcfJointComponent> Joint;
		int32 JointIndex = INDEX_NONE;
		double Control = 0;
		/** Whether SetControl has been called for it. */
		bool bControlled = false;
	};

	/** Adds up every actuator on the same joint as actuator Index and passes the total to the joint. */
	void UpdateJoint(int32 Index);

	TArray<FState> States;
	bool bActuationEnabled = true;
};
