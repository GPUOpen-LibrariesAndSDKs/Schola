// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Engine/EngineTypes.h"
#include "PhysicsControlData.h"
#include "PhysicsEngine/ConstraintDrives.h"
#include "Agent/AgentInterface.h"
#include "PhysicsControlAgentTypes.h"
#include "PhysicsControlAgentComponent.generated.h"

struct FConstraintInstance;
class UPhysicsControlComponent;
class USkeletalMeshComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnPhysicsControlAgentEvent, UPhysicsControlAgentComponent*, Agent);

/**
 * @brief A Schola agent that drives a skeletal mesh through the engine's Physics Control component.
 *
 * Add it to any actor with a UPhysicsControlComponent. The agent does not create controls or decide which bodies
 * simulate: the game sets those up, for example with Create Controls And Body Modifiers From Limb Bones or From
 * Physics Control Asset. The agent exposes each control in JointControlSets as a "joint" with one action and
 * observation value per unlocked axis of the joint's constraint, and controls the skeletal mesh those controls drive.
 * Several agents can share one Physics Control component by using different control sets.
 *
 * Action space: FDictSpace with one Box(N) in [-1, 1] per joint, keyed "Action_" + control name, where N is the
 * number of unlocked angular axes of the joint (1 to 3, or 3 if no constraint is found), holding the active subset
 * of (Twist, Swing1, Swing2) in that order. ActionMode decides how it becomes a control target, and the control's
 * bUseSkeletalAnimation whether that target is an offset from the animation or from the reference pose. With
 * bStrengthActions, each joint also has a Box(1) keyed "Strength_" + control name that scales its drive strength.
 *
 * Observation space: FDictSpace with, depending on ObservationFlags, "Root", one Box per joint keyed by control
 * name ([pose angles, angular velocities, target angles] for the unlocked axes), "PreviousAction", and "KeyBodies".
 * Extra observations (for example IScholaSensor components) are added by the environment that owns the agent.
 *
 * Joint angles are measured in the constraint's reference frames, relative to the reference pose, so they share
 * axes with the lock flags and the actions even when a constraint frame is rotated relative to its bone.
 *
 * The caller chooses the policy and when to observe and act. This component does not tick.
 */
UCLASS(BlueprintType, Blueprintable, ClassGroup = (Schola), meta = (BlueprintSpawnableComponent))
class SCHOLAPHYSICSCONTROL_API UPhysicsControlAgentComponent : public UActorComponent, public IAgent
{
	GENERATED_BODY()

public:
	UPhysicsControlAgentComponent(const FObjectInitializer& ObjectInitializer);

	// ---- IAgent ----
	virtual EAgentStatus GetStatus_Implementation() override { return Status; }
	virtual void SetStatus_Implementation(EAgentStatus NewStatus) override { Status = NewStatus; }
	virtual void Define_Implementation(FInteractionDefinition& OutInteractionDefinition) override;
	virtual void Observe_Implementation(FInstancedStruct& OutObservations) override;
	virtual void Act_Implementation(const FInstancedStruct& InAction) override;

	// ---- Lifecycle ----

	/**
	 * @brief Finds the skeletal mesh and Physics Control component, and builds the joint list from the existing controls.
	 *
	 * The agent never initializes itself: call this once the controls exist, before the agent is defined, observed or
	 * acted on. Calling it again rebuilds the joint list, so call it after changing settings. The interaction
	 * definition may then change, so a policy using this agent must be set up again.
	 * Discovery leaves existing controls and sets untouched. Call ResetControlTargets explicitly to start at zero.
	 * @return True if the agent has at least one joint.
	 */
	UFUNCTION(BlueprintCallable, Category = "Schola|PhysicsControl")
	bool InitializeAgent();

	/** @return True once InitializeAgent has succeeded. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	bool IsAgentInitialized() const { return bAgentInitialized; }

	/** Broadcast every time the agent initializes successfully. */
	UPROPERTY(BlueprintAssignable, Category = "Schola|PhysicsControl")
	FOnPhysicsControlAgentEvent OnAgentInitialized;

	/** Sets the Physics Control component to use. Takes effect on the next (re)initialization. */
	UFUNCTION(BlueprintCallable, Category = "Schola|PhysicsControl")
	void SetPhysicsControl(UPhysicsControlComponent* InPhysicsControl);

	/** @return The skeletal mesh the joint controls drive, found during initialization, or null before it. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	USkeletalMeshComponent* GetSkeletalMesh() const { return SkeletalMesh; }

	/** @return The Physics Control component driving the mesh, or null before initialization. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	UPhysicsControlComponent* GetPhysicsControl() const { return PhysicsControl; }

	/** @return The names of the exposed joints (control names), in the order used for observations. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	TArray<FName> GetJointNames() const;

	/** @return The joints exposed by this agent. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl", meta = (DisplayName = "Get Joints"))
	TArray<FPhysicsControlAgentJoint> K2_GetJoints() const { return Joints; }
	const TArray<FPhysicsControlAgentJoint>& GetJoints() const { return Joints; }

	/** @return The bone used for the "Root" observation. Valid after initialization. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	FName GetResolvedRootBone() const { return ResolvedRootBone; }

	/** @return The world transform of a bone's physics body, or of the bone if it has no body. Up to date right after a physics step, unlike bone transforms. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	FTransform GetBodyWorldTransform(FName BoneName) const;

	/** @return The world transform of the root body. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	FTransform GetRootWorldTransform() const { return GetBodyWorldTransform(ResolvedRootBone); }

	/** @return The heading frame: rotation about world up that follows the character's facing direction. */
	UFUNCTION(BlueprintPure, Category = "Schola|PhysicsControl")
	FQuat GetHeadingRotation() const;

	/** Zeros joint orientation offsets and action history. With strength actions, restores angular strength multipliers to 1. */
	UFUNCTION(BlueprintCallable, Category = "Schola|PhysicsControl")
	void ResetControlTargets();

	// ---- Setup ----

	/** The Physics Control component whose controls the agent drives. If unset, the owner's first one is used. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Setup", meta = (UseComponentPicker, AllowedClasses = "/Script/PhysicsControl.PhysicsControlComponent"))
	FComponentReference PhysicsControlReference;

	// ---- Joints ----

	/**
	 * Control sets whose controls are exposed as joints, for example "ParentSpace", a limb's "ParentSpace_" + limb name,
	 * or a set from the Physics Control Asset. A control in several sets is exposed once. Controls that cannot act as
	 * joints are skipped: world-space controls, controls on other components, and controls whose constraint has every
	 * angular axis locked. Controls that are not exposed are left as the Physics Control component has them.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Joints")
	TArray<FName> JointControlSets = { TEXT("ParentSpace") };

	/** Optional root bone used for the "Root" observation. If None, the topmost parent bone among the joints is used. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Joints")
	FName RootBone;

	// ---- Actions ----

	/** How joint actions become control targets. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action")
	EPhysicsControlActionMode ActionMode = EPhysicsControlActionMode::Direct;

	/** With Incremental, the fraction of the action range the target moves per decision for an action of +/-1. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action", meta = (ClampMin = "0.0", ClampMax = "1.0", EditCondition = "ActionMode == EPhysicsControlActionMode::Incremental"))
	float IncrementalStepFraction = 0.1f;

	/** Low-pass filter on the targets: 0 applies each action immediately, values towards 1 keep more of the previous target. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action", meta = (ClampMin = "0.0", ClampMax = "0.99"))
	float ActionSmoothing = 0.0f;

	/** Default max angles in degrees for an action of +/-1, as (Twist, Swing1, Swing2). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action")
	FVector DefaultMaxAnglesDegrees = FVector(45.0, 45.0, 45.0);

	/**
	 * If true, the max angle of each limited axis is taken from the joint's constraint limit instead of
	 * DefaultMaxAnglesDegrees. The range is centered on the reference pose, so it only matches the limit when the
	 * reference pose is at the center of the constraint's range.
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action")
	bool bUseConstraintLimitsAsActionRange = false;

	/** Per-joint overrides of the max angles, keyed by the joint's child bone name. Take priority over the constraint limits. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action")
	TMap<FName, FVector> MaxAnglesDegreesOverrides;

	/** If true, each joint gets an extra action that scales its angular drive strength (through the control multiplier). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action")
	bool bStrengthActions = false;

	/** Strength multiplier for a strength action of -1. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action", meta = (ClampMin = "0.0", EditCondition = "bStrengthActions"))
	float MinStrengthMultiplier = 0.1f;

	/** Strength multiplier for a strength action of +1. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Action", meta = (ClampMin = "0.0", EditCondition = "bStrengthActions"))
	float MaxStrengthMultiplier = 1.0f;

	// ---- Observations ----

	/** Which observations to produce. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation", meta = (Bitmask, BitmaskEnum = "/Script/ScholaPhysicsControl.EPhysicsControlObservationFlags"))
	int32 ObservationFlags = static_cast<int32>(EPhysicsControlObservationFlags::Root | EPhysicsControlObservationFlags::JointPose | EPhysicsControlObservationFlags::JointVelocity | EPhysicsControlObservationFlags::ControlTarget);

	/** Frame of the root orientation and velocities, and of the key bodies. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation")
	EPhysicsControlObservationFrame ObservationFrame = EPhysicsControlObservationFrame::Heading;

	/** How the root height is measured. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation")
	EPhysicsControlHeightMode HeightMode = EPhysicsControlHeightMode::RelativeToOwner;

	/** Bones whose position and velocity relative to the root are observed with the KeyBodies flag, for example hands and feet. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation")
	TArray<FName> KeyBodies;

	/** Multiplier applied to distances and linear velocities (default converts cm to m). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation")
	float DistanceScale = 0.01f;

	/** Built-in observations are clamped to +/- this, and non-finite values are replaced by zero, so a bad physics step cannot poison a learner. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Schola|PhysicsControl|Observation", meta = (ClampMin = "0.0"))
	float ObservationClamp = 100.0f;

#if WITH_EDITOR
	/**
	 * Logs the joints and action sizes the mesh's physics asset would give, assuming every constraint has a
	 * parent-space control in JointControlSets. Control sets only exist at runtime, so they are not checked here.
	 */
	UFUNCTION(CallInEditor, Category = "Schola|PhysicsControl")
	void PreviewJoints();

	virtual EDataValidationResult IsDataValid(class FDataValidationContext& Context) const override;
#endif

protected:
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

	/** @return True if Flag is set in ObservationFlags. */
	bool HasFlag(EPhysicsControlObservationFlags Flag) const { return (ObservationFlags & static_cast<int32>(Flag)) != 0; }

	/** @return The controls in any of JointControlSets, without duplicates, sorted by name. */
	TArray<FName> GetControlNamesInJointSets() const;

	/** @return The max angles (Twist, Swing1, Swing2) in degrees for a joint. */
	FVector GetMaxAngles(const FPhysicsControlAgentJoint& Joint, const FConstraintInstance* Constraint) const;

	/** @return The physics asset constraint joining two bones, in either order, or null. */
	const FConstraintInstance* FindConstraint(const FName& BoneA, const FName& BoneB) const;

	/** Fills in the unlocked axes and constraint frames of a joint from its constraint. */
	static void InferActiveAxes(FPhysicsControlAgentJoint& Joint, const FConstraintInstance* Constraint);

	/** Appends the first two columns of the rotation matrix (6D representation) to Out. */
	static void AppendRotation6D(const FQuat& Rotation, TArray<float>& Out);

	/** @return The frame the root and key body observations are expressed in. */
	FQuat GetObservationFrameRotation(const FQuat& RootRotation) const;

	/** @return True if the agent is initialized. Otherwise logs an error once, naming the caller. */
	bool CheckInitialized(const TCHAR* Caller);

	/** Throws away everything a previous InitializeAgent set up. */
	void ClearInitialization();

	/** @return True if the joint's control currently applies its target on top of the skeletal animation. */
	bool UsesSkeletalAnimation(const FPhysicsControlAgentJoint& Joint) const;

	/** Converts a normalized (Twist, Swing1, Swing2) target into the bone-space rotation the joint's control drives towards. */
	FQuat NormalizedTargetToBodyRotation(const FPhysicsControlAgentJoint& Joint, const FVector& NormalizedTarget) const;

	/** Reads the current target as (Twist, Swing1, Swing2) in degrees. */
	FVector GetTargetAnglesDegrees(const FPhysicsControlAgentJoint& Joint) const;

	/** Updates only the orientation of the named joint's existing target. */
	void ApplyTarget(const FPhysicsControlAgentJoint& Joint, const FVector& NormalizedTarget);
	UPROPERTY(Transient)
	TObjectPtr<USkeletalMeshComponent> SkeletalMesh;

	UPROPERTY(Transient)
	TObjectPtr<UPhysicsControlComponent> PhysicsControl;

	/** Joints in observation order. */
	TArray<FPhysicsControlAgentJoint> Joints;

	/** Last normalized action per joint, parallel to Joints. */
	TArray<FVector> LastActions;

	/** Current normalized target per joint (after incremental accumulation and smoothing), parallel to Joints. */
	TArray<FVector> CurrentTargets;

	/** Rotation of the root bone in component space in the reference pose, used to find the heading. */
	FQuat ReferenceRootRotation = FQuat::Identity;

	FName ResolvedRootBone;

	bool bAgentInitialized = false;

	EAgentStatus Status = EAgentStatus::Running;
};
