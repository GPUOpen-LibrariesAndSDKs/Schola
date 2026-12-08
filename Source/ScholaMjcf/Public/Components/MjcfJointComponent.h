// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "PhysicsEngine/PhysicsConstraintComponent.h"

#include "MjcfJointComponent.generated.h"

/** The motion of a physics constraint that stands for one MuJoCo joint. */
UENUM(BlueprintType)
enum class EMjcfJointAxis : uint8
{
	/** Sliding along the constraint's X, Y, or Z axis. */
	LinearX,
	LinearY,
	LinearZ,
	/** Turning about the constraint's X axis. */
	Twist,
	/** Turning about the constraint's Y axis. */
	Swing2,
	/** Turning about the constraint's Z axis. */
	Swing1,
	/** A ball joint, which turns about all three. */
	Ball,
};

/** One MuJoCo joint of a body. Positions are in radians for hinges and meters for slides, and forces in N·m or N, as in MuJoCo. */
USTRUCT(BlueprintType)
struct SCHOLAMJCF_API FMjcfImportedJoint
{
	GENERATED_BODY()

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FName Name;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	EMjcfJointAxis Axis = EMjcfJointAxis::Twist;

	/** 1 when the MuJoCo joint axis points along the constraint's axis and -1 when it points the other way. */
	UPROPERTY()
	double Direction = 1;

	/** The joint position of the pose written in the MJCF file, which is the joint's ref. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double InitialPosition = 0;

	/**
	 * The joint position at which the constraint is at rest. Unreal's limits reach equally far both ways from there, so for a
	 * limited joint this is the middle of its range.
	 */
	UPROPERTY()
	double Reference = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Stiffness = 0;

	/** The joint position at which the spring has no force. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double SpringRef = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Damping = 0;

	/** Dry friction: the force or torque needed to start the joint moving. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double FrictionLoss = 0;

	/** How much the bodies beyond the joint resist it at the starting pose: kg·m² for hinges and kg for slides. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Inertia = 0;

	// What the actuators on this joint add, set while playing by UMjcfActuatorComponent.
	double ActuatorStiffness = 0;
	double ActuatorDamping = 0;
	double ActuatorForce = 0;
	/** The most force the actuators may apply, or 0 for no limit. */
	double ActuatorMaxForce = 0;

	/** The force of the joint's motors, which the component applies to the bodies itself because no drive stands for it. */
	double DirectForce = 0;
};

/**
 * The physics constraint between a MuJoCo body and its parent, which stands for all of the body's joints.
 *
 * The importer sets up the constraint's free axes and limits. While playing, this component turns each joint's spring,
 * damping, and actuators into the constraint's drives, adds the joint's dry friction, and reports joint positions the way
 * MuJoCo measures them.
 */
UCLASS(ClassGroup = (Schola), meta = (BlueprintSpawnableComponent))
class SCHOLAMJCF_API UMjcfJointComponent : public UPhysicsConstraintComponent
{
	GENERATED_BODY()

public:
	UMjcfJointComponent();

	/** The body's joints, in the order MuJoCo applies them. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	TArray<FMjcfImportedJoint> Joints;

	UFUNCTION(BlueprintPure, Category = "MuJoCo")
	TArray<FName> GetJointNames() const;

	/** Returns the joint's position in radians or meters, with MuJoCo's zero and sign, or 0 if there is no such joint. */
	UFUNCTION(BlueprintPure, Category = "MuJoCo")
	double GetJointPosition(FName JointName) const;

	/** Returns the joint's speed in radians or meters per second, with MuJoCo's sign, or 0 if there is no such joint. */
	UFUNCTION(BlueprintPure, Category = "MuJoCo")
	double GetJointVelocity(FName JointName) const;

	/** Returns the index in Joints of the joint called JointName, or INDEX_NONE. */
	int32 FindJoint(FName JointName) const;

	double GetPosition(int32 JointIndex) const;
	double GetVelocity(int32 JointIndex) const;

	/**
	 * Sets what the actuators on a joint add up to: the force on the joint is
	 * Force - Stiffness * position - Damping * velocity, in MuJoCo's units, limited to MaxForce when that is positive.
	 */
	void SetActuation(int32 JointIndex, double Stiffness, double Damping, double Force, double MaxForce);

	virtual void InitializeComponent() override;
	virtual void OnUnregister() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

private:
	/** Sets the constraint's drives from the joints' springs, damping, and actuators. */
	void UpdateDrives();

	/** Orientation target for a limited twist with a potentially ambiguous quaternion error. */
	FQuat GetLimitedTwistTarget() const;

	/** Creates the second constraint that holds the joints still until something overcomes their dry friction. */
	void InitFriction();

	/**
	 * Returns where the body's constraint frame is, seen from its parent's, once each joint has moved by Displacement from
	 * the pose at which the two frames coincide.
	 */
	FTransform PoseAt(TFunctionRef<double(const FMjcfImportedJoint&)> Displacement) const;

	/** Returns the constraint frame attached to the body (Frame1) or to its parent (Frame2), in world space. */
	FTransform GetFrameTransform(EConstraintFrame::Type Frame) const;

	/** Returns FileFrame2 in world space. */
	FTransform GetFileFrameTransform() const;

	/**
	 * The body's hinges as turns about the constraint's three axes, in the order MuJoCo applies them, followed by the axes
	 * without a hinge, which the constraint keeps from turning.
	 */
	struct FTurns
	{
		/** The constraint axis of each turn: 0, 1, or 2 for X, Y, or Z. */
		int32 Axes[3] = { 0, 1, 2 };

		/** The index in Joints of each turn's hinge, or INDEX_NONE. */
		int32 Joints[3] = { INDEX_NONE, INDEX_NONE, INDEX_NONE };

		/** In radians, from the pose in the MJCF file. */
		double Angles[3] = {};

		/**
		 * In FileFrame2's axes. The relative angular velocity dotted with one of these is how fast that turn turns, and a
		 * torque along one turns that hinge alone.
		 */
		FVector Reciprocals[3];

		/** Returns which turn is the hinge Joints[JointIndex], or INDEX_NONE. */
		int32 Find(int32 JointIndex) const;
	};

	/** Splits Rotation, the body's constraint frame seen from FileFrame2, into the turns of the body's hinges. */
	FTurns GetTurns(const FQuat& Rotation) const;

	/**
	 * Where the parent's constraint frame was before InitializeComponent moved it, in the parent body's space: where the
	 * body's frame is at the pose in the MJCF file. Joint positions are measured from it.
	 */
	FTransform FileFrame2;

	bool bTrackLimitedTwistTarget = false;

	/** An unlimited constraint between the same bodies whose only effect is the joints' dry friction. */
	FConstraintInstance FrictionConstraint;
};
