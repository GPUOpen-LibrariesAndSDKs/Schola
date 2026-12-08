// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Components/MjcfActuatorComponent.h"
#include "Components/MjcfJointComponent.h"
#include "GameFramework/Actor.h"

DEFINE_LOG_CATEGORY_STATIC(LogScholaMjcfActuator, Log, All);

TArray<FName> UMjcfActuatorComponent::GetActuatorNames() const
{
	TArray<FName> Names;
	for (const FMjcfImportedActuator& Actuator : Actuators)
	{
		Names.Add(Actuator.Name);
	}
	return Names;
}

void UMjcfActuatorComponent::SetControl(FName ActuatorName, double Value)
{
	const int32 Index = Actuators.IndexOfByPredicate([ActuatorName](const FMjcfImportedActuator& Actuator) { return Actuator.Name == ActuatorName; });
	if (Index == INDEX_NONE)
	{
		UE_LOG(LogScholaMjcfActuator, Warning, TEXT("%s has no actuator called \"%s\""), *GetPathNameSafe(GetOwner()), *ActuatorName.ToString());
		return;
	}
	if (!States.IsValidIndex(Index))
	{
		UE_LOG(LogScholaMjcfActuator, Warning, TEXT("Ignored the control for \"%s\" because %s hasn't begun play"), *ActuatorName.ToString(), *GetPathNameSafe(GetOwner()));
		return;
	}
	const FMjcfImportedActuator& Actuator = Actuators[Index];
	States[Index].Control = Actuator.bControlLimited ? FMath::Clamp(Value, Actuator.ControlRange.X, Actuator.ControlRange.Y) : Value;
	States[Index].bControlled = true;
	if (bActuationEnabled)
	{
		UpdateJoint(Index);
	}
}

double UMjcfActuatorComponent::GetControl(FName ActuatorName) const
{
	const int32 Index = Actuators.IndexOfByPredicate([ActuatorName](const FMjcfImportedActuator& Actuator) { return Actuator.Name == ActuatorName; });
	return States.IsValidIndex(Index) ? States[Index].Control : 0;
}

void UMjcfActuatorComponent::SetActuationEnabled(bool bEnabled)
{
	if (bActuationEnabled != bEnabled)
	{
		bActuationEnabled = bEnabled;
		for (int32 Index = 0; Index < States.Num(); ++Index)
		{
			UpdateJoint(Index);
		}
	}
}

void UMjcfActuatorComponent::BeginPlay()
{
	Super::BeginPlay();

	TInlineComponentArray<UMjcfJointComponent*> JointComponents(GetOwner());
	States.SetNum(Actuators.Num());
	for (int32 Index = 0; Index < Actuators.Num(); ++Index)
	{
		const FMjcfImportedActuator& Actuator = Actuators[Index];
		FState& State = States[Index];
		for (UMjcfJointComponent* Component : JointComponents)
		{
			State.JointIndex = Component->FindJoint(Actuator.Joint);
			if (State.JointIndex != INDEX_NONE)
			{
				State.Joint = Component;
				break;
			}
		}
		if (!State.Joint.IsValid())
		{
			UE_LOG(LogScholaMjcfActuator, Warning, TEXT("Actuator \"%s\" of %s does nothing because there is no joint called \"%s\""),
				*Actuator.Name.ToString(), *GetPathNameSafe(GetOwner()), *Actuator.Joint.ToString());
			continue;
		}
		// A position actuator starts with the control that asks for the pose the model is in, rather than MuJoCo's 0, which
		// would move every joint to its zero as soon as the level starts.
		if (Actuator.Bias.Y < 0 && Actuator.Gain != 0)
		{
			const double InitialPosition = State.Joint->Joints[State.JointIndex].InitialPosition;
			State.Control = -(Actuator.Bias.X + Actuator.Bias.Y * Actuator.Gear * InitialPosition) / Actuator.Gain;
			if (Actuator.bControlLimited)
			{
				State.Control = FMath::Clamp(State.Control, Actuator.ControlRange.X, Actuator.ControlRange.Y);
			}
		}
	}
	for (int32 Index = 0; Index < Actuators.Num(); ++Index)
	{
		UpdateJoint(Index);
	}
}

void UMjcfActuatorComponent::UpdateJoint(int32 Index)
{
	UMjcfJointComponent* Joint = States[Index].Joint.Get();
	if (!Joint)
	{
		return;
	}
	const int32 JointIndex = States[Index].JointIndex;
	if (!bActuationEnabled)
	{
		Joint->SetActuation(JointIndex, 0, 0, 0, 0);
		return;
	}
	const FMjcfImportedJoint& JointSettings = Joint->Joints[JointIndex];

	// In joint terms, each actuator is a spring, a damper, and a constant force. See FMjcfImportedActuator.
	double Stiffness = 0;
	double Damping = 0;
	double Force = 0;
	double MaxForce = 0;
	for (int32 Other = 0; Other < Actuators.Num(); ++Other)
	{
		const FState& State = States[Other];
		if (State.Joint != Joint || State.JointIndex != JointIndex)
		{
			continue;
		}
		const FMjcfImportedActuator& Actuator = Actuators[Other];
		const double GearSquared = Actuator.Gear * Actuator.Gear;
		if (Actuator.IsMotor() && !State.bControlled)
		{
			// Critically damped, so the joint settles without swinging.
			const double Frequency = UE_DOUBLE_TWO_PI * HoldFrequency;
			const double HoldStiffness = JointSettings.Inertia * Frequency * Frequency;
			Stiffness += HoldStiffness;
			Damping += 2 * JointSettings.Inertia * Frequency;
			Force += HoldStiffness * JointSettings.InitialPosition;
			continue;
		}

		double Constant = Actuator.Gain * State.Control + Actuator.Bias.X;
		if (Actuator.bForceLimited)
		{
			if (Actuator.IsMotor())
			{
				Constant = FMath::Clamp(Constant, Actuator.ForceRange.X, Actuator.ForceRange.Y);
			}
			else
			{
				// A drive has one limit for its spring and damper together, which is the closest thing Unreal has.
				MaxForce = FMath::Max(MaxForce, FMath::Abs(Actuator.Gear) * FMath::Max(FMath::Abs(Actuator.ForceRange.X), FMath::Abs(Actuator.ForceRange.Y)));
			}
		}
		Stiffness += -Actuator.Bias.Y * GearSquared;
		Damping += -Actuator.Bias.Z * GearSquared;
		Force += Actuator.Gear * Constant;
	}
	Joint->SetActuation(JointIndex, Stiffness, Damping, Force, MaxForce);
}
