// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "PhysicsControlAgentTypes.generated.h"

/**
 * @brief Flags selecting which observations a UPhysicsControlAgentComponent produces.
 */
UENUM(BlueprintType, meta = (Bitflags, UseEnumValuesAsMaskValuesInEditor = "true"))
enum class EPhysicsControlObservationFlags : uint8
{
	None           = 0 UMETA(Hidden),
	/** Root body state: height, orientation (6D), linear and angular velocity, in the root observation frame. Key: "Root". */
	Root           = 1 << 0,
	/** Per-joint angle (radians) of the child relative to its parent, one value per unlocked axis (Twist, Swing1, Swing2). */
	JointPose      = 1 << 1,
	/** Per-joint relative angular velocity (rad/s) of the child relative to its parent, one value per unlocked axis. */
	JointVelocity  = 1 << 2,
	/** Per-joint current control target angle (radians), one value per unlocked axis. */
	ControlTarget  = 1 << 3,
	/** The last normalized action of every joint, concatenated in joint order. Key: "PreviousAction". */
	PreviousAction = 1 << 4,
	/** Position and linear velocity of each KeyBodies bone relative to the root, in the root observation frame. Key: "KeyBodies". */
	KeyBodies      = 1 << 5,
};
ENUM_CLASS_FLAGS(EPhysicsControlObservationFlags);

/**
 * @brief How a joint action is turned into a control target.
 *
 * What the target is relative to comes from each control's bUseSkeletalAnimation: with it, the target is an offset
 * from the animation pose about the joint's constraint axes; without it, the target is a joint angle where zero is
 * the physics asset's reference pose.
 */
UENUM(BlueprintType)
enum class EPhysicsControlActionMode : uint8
{
	/** The action is the target. */
	Direct,
	/** The action moves the target by a fraction of the action range each decision, which gives smoother motion. */
	Incremental,
};

/**
 * @brief The frame the root and key body observations are expressed in.
 */
UENUM(BlueprintType)
enum class EPhysicsControlObservationFrame : uint8
{
	/** The root body's own frame. */
	RootBody,
	/** A gravity-aligned frame that only follows the character's facing direction, so the policy does not see absolute yaw. */
	Heading,
};

/**
 * @brief How the root height observation is measured.
 */
UENUM(BlueprintType)
enum class EPhysicsControlHeightMode : uint8
{
	/** World Z. Only meaningful when the floor is at Z = 0. */
	World,
	/** Height above the owning actor's origin. */
	RelativeToOwner,
};

/**
 * @brief Description of one joint (a parent-space physics control) exposed by the agent.
 */
USTRUCT(BlueprintType)
struct SCHOLAPHYSICSCONTROL_API FPhysicsControlAgentJoint
{
	GENERATED_BODY()

	/** Name of the PhysicsControl control. Also the key of the joint's observation, and of its action with an "Action_" prefix. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	FName ControlName;

	/** Bone driving the control. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	FName ParentBone;

	/** Bone being driven by the control. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	FName ChildBone;

	/** Max |angle| in degrees that an action of +/-1 maps to, as (Twist, Swing1, Swing2). */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	FVector MaxAnglesDegrees = FVector(45.0, 45.0, 45.0);

	/** Whether each rotational axis (Twist, Swing1, Swing2) can move, inferred from the joint's constraint. All true if no constraint is found. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	bool bTwistActive = true;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	bool bSwing1Active = true;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Joint")
	bool bSwing2Active = true;

	/**
	 * Rotation of the constraint's reference frame relative to the child body (Frame1) and the parent body (Frame2).
	 * Twist and swing are defined in these frames, so they are needed to convert between joint angles and the
	 * bone-space rotations a control drives towards. Identity if no constraint is found.
	 */
	FQuat ChildFrame = FQuat::Identity;
	FQuat ParentFrame = FQuat::Identity;

	/**
	 * The joint's rotation in constraint space (Frame1 relative to Frame2) when the skeleton is in its reference
	 * pose. Physics assets do not always author their constraint frames so that this is identity, so angles and
	 * actions are measured relative to it: zero always means the reference pose.
	 */
	FQuat ReferenceConstraintRotation = FQuat::Identity;

	/** @return The number of action dimensions for this joint (the number of unlocked rotational axes). */
	int32 GetNumActionDims() const
	{
		return (bTwistActive ? 1 : 0) + (bSwing1Active ? 1 : 0) + (bSwing2Active ? 1 : 0);
	}
};
