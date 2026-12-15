// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "PhysicsControlAgentComponent.h"
#include "LogScholaPhysicsControl.h"
#include "Misc/EngineVersionComparison.h"
#include "PhysicsControlJointFrames.h"
#include "PhysicsControlRecordAccess.h"

#include "AnimationRuntime.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Actor.h"
#include "PhysicsControlComponent.h"
#include "PhysicsEngine/BodyInstance.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/ConstraintInstance.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "ReferenceSkeleton.h"
#if WITH_EDITOR
#include "Misc/DataValidation.h"
#endif

#include "Points/BoxPoint.h"
#include "Points/DictPoint.h"
#include "Spaces/BoxSpace.h"
#include "Spaces/DictSpace.h"

using namespace ScholaPhysicsControl;

namespace
{
	const FString RootKey = TEXT("Root");
	const FString PreviousActionKey = TEXT("PreviousAction");
	const FString KeyBodiesKey = TEXT("KeyBodies");
	const FString ActionPrefix = TEXT("Action_");
	const FString StrengthPrefix = TEXT("Strength_");
	constexpr int32 RootObservationSize = 1 + 6 + 3 + 3;
	constexpr int32 KeyBodyObservationSize = 3 + 3;

	TInstancedStruct<FSpace> MakeUnboundedBoxSpace(int32 NumDimensions)
	{
		TArray<FBoxSpaceDimension> Dimensions;
		Dimensions.Init(FBoxSpaceDimension::Unbounded(), NumDimensions);
		return TInstancedStruct<FSpace>::Make<FBoxSpace>(FBoxSpace(Dimensions));
	}

	TInstancedStruct<FSpace> MakeUnitBoxSpace(int32 NumDimensions)
	{
		TArray<float> Low;
		TArray<float> High;
		Low.Init(-1.0f, NumDimensions);
		High.Init(1.0f, NumDimensions);
		return TInstancedStruct<FSpace>::Make<FBoxSpace>(FBoxSpace(Low, High));
	}

	/** Appends the components of a (Twist, Swing1, Swing2) vector for the joint's unlocked axes. */
	void AppendActiveAxes(const FPhysicsControlAgentJoint& Joint, const FVector& Values, TArray<float>& Out)
	{
		if (Joint.bTwistActive)
		{
			Out.Add(static_cast<float>(Values.X));
		}
		if (Joint.bSwing1Active)
		{
			Out.Add(static_cast<float>(Values.Y));
		}
		if (Joint.bSwing2Active)
		{
			Out.Add(static_cast<float>(Values.Z));
		}
	}

	FVector AnglesToDegrees(const JointFrames::FJointAngles& Angles)
	{
		return FVector(Angles.Twist, Angles.Swing1, Angles.Swing2);
	}

	void SetAngularStrengthMultiplier(UPhysicsControlComponent& Control, FName Name, float Strength)
	{
		// UE enables every field by default, even on sparse multipliers.
		FPhysicsControlSparseMultiplier Multiplier;
		Multiplier.bEnableLinearStrengthMultiplier = false;
		Multiplier.bEnableLinearDampingRatioMultiplier = false;
		Multiplier.bEnableLinearExtraDampingMultiplier = false;
		Multiplier.bEnableMaxForceMultiplier = false;
		Multiplier.bEnableAngularStrengthMultiplier = true;
		Multiplier.bEnableAngularDampingRatioMultiplier = false;
		Multiplier.bEnableAngularExtraDampingMultiplier = false;
		Multiplier.bEnableMaxTorqueMultiplier = false;
		Multiplier.AngularStrengthMultiplier = Strength;
#if UE_VERSION_OLDER_THAN(5, 7, 0)
		Control.SetControlSparseMultiplier(Name, Multiplier, /*bEnableControl=*/false);
#else
		Control.SetControlSparseMultiplier(Name, Multiplier, /*bEnableControl=*/false, true, false);
#endif
	}

	void AppendVector(const FVector& V, TArray<float>& Out)
	{
		Out.Add(static_cast<float>(V.X));
		Out.Add(static_cast<float>(V.Y));
		Out.Add(static_cast<float>(V.Z));
	}
}

UPhysicsControlAgentComponent::UPhysicsControlAgentComponent(const FObjectInitializer& ObjectInitializer)
	: Super(ObjectInitializer)
{
	PrimaryComponentTick.bCanEverTick = false;
	PrimaryComponentTick.bStartWithTickEnabled = false;
}

bool UPhysicsControlAgentComponent::CheckInitialized(const TCHAR* Caller)
{
	if (!this->bAgentInitialized)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: {1} called before InitializeAgent succeeded. Call InitializeAgent once the Physics Control controls exist.", this->GetReadableName(), Caller);
	}
	return this->bAgentInitialized;
}

void UPhysicsControlAgentComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	Super::EndPlay(EndPlayReason);
}

void UPhysicsControlAgentComponent::SetPhysicsControl(UPhysicsControlComponent* InPhysicsControl)
{
	this->PhysicsControl = InPhysicsControl;
	if (this->bAgentInitialized)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Warning, "{0}: SetPhysicsControl called after initialization. Call InitializeAgent again to use the new component.", this->GetReadableName());
	}
}

TArray<FName> UPhysicsControlAgentComponent::GetControlNamesInJointSets() const
{
	TSet<FName> Names;
	for (const FName& SetName : this->JointControlSets)
	{
		Names.Append(this->PhysicsControl->GetControlNamesInSet(SetName));
	}
	TArray<FName> Sorted = Names.Array();
	// Keep a deterministic order, independent of creation order.
	Sorted.Sort([](const FName& A, const FName& B) { return A.ToString() < B.ToString(); });
	return Sorted;
}

const FConstraintInstance* UPhysicsControlAgentComponent::FindConstraint(const FName& BoneA, const FName& BoneB) const
{
	if (!this->SkeletalMesh)
	{
		return nullptr;
	}
	for (const FConstraintInstance* Constraint : this->SkeletalMesh->Constraints)
	{
		if (Constraint &&
			((Constraint->ConstraintBone1 == BoneA && Constraint->ConstraintBone2 == BoneB) ||
			 (Constraint->ConstraintBone1 == BoneB && Constraint->ConstraintBone2 == BoneA)))
		{
			return Constraint;
		}
	}
	return nullptr;
}

void UPhysicsControlAgentComponent::InferActiveAxes(FPhysicsControlAgentJoint& Joint, const FConstraintInstance* Constraint)
{
	if (!Constraint)
	{
		return;
	}

	Joint.bTwistActive = Constraint->GetAngularTwistMotion() != EAngularConstraintMotion::ACM_Locked;
	Joint.bSwing1Active = Constraint->GetAngularSwing1Motion() != EAngularConstraintMotion::ACM_Locked;
	Joint.bSwing2Active = Constraint->GetAngularSwing2Motion() != EAngularConstraintMotion::ACM_Locked;

	// Frame1 is attached to the child body and Frame2 to the parent body (constraints are child then parent).
	const FQuat Frame1 = Constraint->GetRefFrame(EConstraintFrame::Frame1).GetRotation().GetNormalized();
	const FQuat Frame2 = Constraint->GetRefFrame(EConstraintFrame::Frame2).GetRotation().GetNormalized();
	const bool bChildIsBone1 = Constraint->ConstraintBone1 == Joint.ChildBone;
	Joint.ChildFrame = bChildIsBone1 ? Frame1 : Frame2;
	Joint.ParentFrame = bChildIsBone1 ? Frame2 : Frame1;
}

FVector UPhysicsControlAgentComponent::GetMaxAngles(const FPhysicsControlAgentJoint& Joint, const FConstraintInstance* Constraint) const
{
	if (const FVector* Override = this->MaxAnglesDegreesOverrides.Find(Joint.ChildBone))
	{
		return *Override;
	}
	FVector MaxAngles = this->DefaultMaxAnglesDegrees;
	if (this->bUseConstraintLimitsAsActionRange && Constraint)
	{
		if (Constraint->GetAngularTwistMotion() == EAngularConstraintMotion::ACM_Limited)
		{
			MaxAngles.X = Constraint->GetAngularTwistLimit();
		}
		if (Constraint->GetAngularSwing1Motion() == EAngularConstraintMotion::ACM_Limited)
		{
			MaxAngles.Y = Constraint->GetAngularSwing1Limit();
		}
		if (Constraint->GetAngularSwing2Motion() == EAngularConstraintMotion::ACM_Limited)
		{
			MaxAngles.Z = Constraint->GetAngularSwing2Limit();
		}
	}
	return MaxAngles;
}

void UPhysicsControlAgentComponent::ClearInitialization()
{
	this->Joints.Reset();
	this->LastActions.Reset();
	this->CurrentTargets.Reset();
	this->ResolvedRootBone = NAME_None;
	this->SkeletalMesh = nullptr;
	this->bAgentInitialized = false;
	this->Status = EAgentStatus::Running;
}

bool UPhysicsControlAgentComponent::InitializeAgent()
{
	this->ClearInitialization();

	AActor* Owner = this->GetOwner();
	if (!this->PhysicsControl)
	{
		this->PhysicsControl = Cast<UPhysicsControlComponent>(this->PhysicsControlReference.GetComponent(Owner));
	}
	if (!this->PhysicsControl && Owner)
	{
		this->PhysicsControl = Owner->FindComponentByClass<UPhysicsControlComponent>();
	}
	if (!this->PhysicsControl)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: No Physics Control component was found.", this->GetReadableName());
		this->Status = EAgentStatus::Error;
		return false;
	}

	// The mesh is the one the controls drive: the first skeletal mesh that a control in the joint sets acts within.
	const TArray<FName> CandidateControls = this->GetControlNamesInJointSets();
	for (const FName& ControlName : CandidateControls)
	{
		const FPhysicsControlRecord* Record = FPhysicsControlRecordAccess::GetControlRecord(*this->PhysicsControl, ControlName);
		USkeletalMeshComponent* ChildMesh = Record ? Cast<USkeletalMeshComponent>(Record->ChildComponent.Get()) : nullptr;
		if (ChildMesh && Record->ParentComponent.Get() == ChildMesh)
		{
			this->SkeletalMesh = ChildMesh;
			break;
		}
	}
	if (!this->SkeletalMesh)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: No parent-space controls of a skeletal mesh were found in control sets [{1}]. Create the controls before the agent initializes (for example with Create Controls And Body Modifiers From Limb Bones), and check JointControlSets.",
			this->GetReadableName(), FString::JoinBy(this->JointControlSets, TEXT(", "), [](const FName& Name) { return Name.ToString(); }));
		this->Status = EAgentStatus::Error;
		return false;
	}
	const USkeletalMesh* MeshAsset = this->SkeletalMesh->GetSkeletalMeshAsset();
	if (!MeshAsset || !this->SkeletalMesh->GetPhysicsAsset())
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: Skeletal mesh component {1} has no skeletal mesh asset or no physics asset.", this->GetReadableName(), this->SkeletalMesh->GetName());
		this->Status = EAgentStatus::Error;
		return false;
	}

	// The reference pose in component space, to find each joint's rotation at zero.
	const FReferenceSkeleton& RefSkeleton = MeshAsset->GetRefSkeleton();
	TArray<FTransform> RefComponentSpace;
	FAnimationRuntime::FillUpComponentSpaceTransforms(RefSkeleton, RefSkeleton.GetRefBonePose(), RefComponentSpace);

	// Skipped controls are left exactly as the Physics Control component has them.
	auto Skip = [this](const FName& ControlName, const TCHAR* Reason)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Log, "{0}: control {1} is not exposed as a joint: {2}.", this->GetReadableName(), ControlName.ToString(), Reason);
	};
	for (const FName& ControlName : CandidateControls)
	{
		const FPhysicsControlRecord* Record = FPhysicsControlRecordAccess::GetControlRecord(*this->PhysicsControl, ControlName);
		if (!Record)
		{
			continue;
		}

		// Actions are joint angles in the frame of a constraint between two bodies of the mesh, so the control has to
		// join two bones of the mesh.
		const FName ParentBone = Record->PhysicsControl.ParentBoneName;
		const FName ChildBone = Record->PhysicsControl.ChildBoneName;
		const USkeletalMeshComponent* Mesh = this->SkeletalMesh.Get();
		if (ParentBone.IsNone() || Record->ParentComponent.Get() == nullptr)
		{
			Skip(ControlName, TEXT("world-space controls are not supported"));
			continue;
		}
		if (Record->ParentComponent.Get() != Mesh || Record->ChildComponent.Get() != Mesh)
		{
			Skip(ControlName, TEXT("it is not between two bodies of the agent's skeletal mesh"));
			continue;
		}
		const int32 ParentIndex = RefSkeleton.FindBoneIndex(ParentBone);
		const int32 ChildIndex = RefSkeleton.FindBoneIndex(ChildBone);
		if (ParentIndex == INDEX_NONE || ChildIndex == INDEX_NONE)
		{
			Skip(ControlName, TEXT("its bones are not in the skeleton"));
			continue;
		}
		const FQuat RefBodyRotation = RefComponentSpace[ParentIndex].GetRotation().Inverse() * RefComponentSpace[ChildIndex].GetRotation();

		FPhysicsControlAgentJoint Joint;
		Joint.ControlName = ControlName;
		Joint.ParentBone = ParentBone;
		Joint.ChildBone = ChildBone;
		const FConstraintInstance* Constraint = this->FindConstraint(ParentBone, ChildBone);
		InferActiveAxes(Joint, Constraint);
		Joint.MaxAnglesDegrees = this->GetMaxAngles(Joint, Constraint);
		Joint.ReferenceConstraintRotation = JointFrames::BodyToConstraintRotation(Joint.ChildFrame, Joint.ParentFrame, RefBodyRotation);
		if (Joint.GetNumActionDims() == 0)
		{
			Skip(ControlName, TEXT("every angular axis of its constraint is locked"));
			continue;
		}

		this->Joints.Add(Joint);
	}

	if (this->Joints.IsEmpty())
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: No joints were found in control sets [{1}]. Create the controls before the agent initializes (for example with Create Controls And Body Modifiers From Limb Bones), and check JointControlSets.",
			this->GetReadableName(), FString::JoinBy(this->JointControlSets, TEXT(", "), [](const FName& Name) { return Name.ToString(); }));
		this->Status = EAgentStatus::Error;
		return false;
	}

	// Without an animation, the skeletal pose is the simulated pose, so animation-relative targets would chase the
	// character's own motion instead of holding a pose.
	if (!this->SkeletalMesh->GetAnimInstance())
	{
		TArray<FString> AnimationRelative;
		for (const FPhysicsControlAgentJoint& Joint : this->Joints)
		{
			if (this->UsesSkeletalAnimation(Joint))
			{
				AnimationRelative.Add(Joint.ControlName.ToString());
			}
		}
		if (!AnimationRelative.IsEmpty())
		{
			UE_LOGFMT(LogScholaPhysicsControl, Warning, "{0}: {1} has no animation instance, but {2} joint controls use skeletal animation ({3}), so their targets are offsets from the simulated pose. Create the controls with bUseSkeletalAnimation off if the mesh is not animated.",
				this->GetReadableName(), this->SkeletalMesh->GetName(), AnimationRelative.Num(), FString::Join(AnimationRelative, TEXT(", ")));
		}
	}

	// Resolve the root: the topmost parent bone that is not the child of any joint.
	this->ResolvedRootBone = this->RootBone;
	if (this->ResolvedRootBone.IsNone())
	{
		TSet<FName> ChildBones;
		for (const FPhysicsControlAgentJoint& Joint : this->Joints)
		{
			ChildBones.Add(Joint.ChildBone);
		}
		int32 BestIndex = INDEX_NONE;
		for (const FPhysicsControlAgentJoint& Joint : this->Joints)
		{
			const int32 Index = RefSkeleton.FindBoneIndex(Joint.ParentBone);
			if (!ChildBones.Contains(Joint.ParentBone) && (BestIndex == INDEX_NONE || Index < BestIndex))
			{
				BestIndex = Index;
				this->ResolvedRootBone = Joint.ParentBone;
			}
		}
	}
	if (this->ResolvedRootBone.IsNone())
	{
		this->ResolvedRootBone = this->Joints[0].ParentBone;
	}
	const int32 RootIndex = RefSkeleton.FindBoneIndex(this->ResolvedRootBone);
	this->ReferenceRootRotation = RootIndex != INDEX_NONE ? RefComponentSpace[RootIndex].GetRotation() : FQuat::Identity;

	this->LastActions.Init(FVector::ZeroVector, this->Joints.Num());
	this->CurrentTargets.Init(FVector::ZeroVector, this->Joints.Num());
	// Stateful actions start from the existing drive target, not an implicit reset.
	if (this->ActionMode == EPhysicsControlActionMode::Incremental || this->ActionSmoothing > 0.0f)
	{
		for (int32 Index = 0; Index < this->Joints.Num(); ++Index)
		{
			const FPhysicsControlAgentJoint& Joint = this->Joints[Index];
			const FVector Degrees = this->GetTargetAnglesDegrees(Joint);
			auto Normalize = [](bool bActive, double Angle, double Range)
			{
				return bActive && !FMath::IsNearlyZero(Range) ? FMath::Clamp(Angle / Range, -1.0, 1.0) : 0.0;
			};
			this->CurrentTargets[Index] = FVector(
				Normalize(Joint.bTwistActive, Degrees.X, Joint.MaxAnglesDegrees.X),
				Normalize(Joint.bSwing1Active, Degrees.Y, Joint.MaxAnglesDegrees.Y),
				Normalize(Joint.bSwing2Active, Degrees.Z, Joint.MaxAnglesDegrees.Z));
		}
	}
	this->bAgentInitialized = true;
	this->Status = EAgentStatus::Running;
	UE_LOGFMT(LogScholaPhysicsControl, Log, "{0}: {1} joints, root bone {2}.", this->GetReadableName(), this->Joints.Num(), this->ResolvedRootBone.ToString());
	this->OnAgentInitialized.Broadcast(this);
	return true;
}

FTransform UPhysicsControlAgentComponent::GetBodyWorldTransform(FName BoneName) const
{
	if (!this->SkeletalMesh)
	{
		return FTransform::Identity;
	}
	if (const FBodyInstance* Body = this->SkeletalMesh->GetBodyInstance(BoneName); Body && Body->IsValidBodyInstance())
	{
		return Body->GetUnrealWorldTransform();
	}
	return this->SkeletalMesh->GetSocketTransform(BoneName, RTS_World);
}

FQuat UPhysicsControlAgentComponent::GetHeadingRotation() const
{
	// The rotation the mesh component would have if the character were in its reference pose with the root where it is now.
	const FQuat CharacterRotation = this->GetRootWorldTransform().GetRotation() * this->ReferenceRootRotation.Inverse();
	FVector Forward = CharacterRotation.GetForwardVector();
	Forward.Z = 0.0;
	if (!Forward.Normalize())
	{
		const AActor* Owner = this->GetOwner();
		Forward = Owner ? Owner->GetActorForwardVector() : FVector::ForwardVector;
		Forward.Z = 0.0;
		if (!Forward.Normalize())
		{
			Forward = FVector::ForwardVector;
		}
	}
	return FQuat(FVector::UpVector, FMath::Atan2(Forward.Y, Forward.X));
}

FQuat UPhysicsControlAgentComponent::GetObservationFrameRotation(const FQuat& RootRotation) const
{
	return this->ObservationFrame == EPhysicsControlObservationFrame::Heading ? this->GetHeadingRotation() : RootRotation;
}

TArray<FName> UPhysicsControlAgentComponent::GetJointNames() const
{
	TArray<FName> Names;
	Names.Reserve(this->Joints.Num());
	for (const FPhysicsControlAgentJoint& Joint : this->Joints)
	{
		Names.Add(Joint.ControlName);
	}
	return Names;
}

bool UPhysicsControlAgentComponent::UsesSkeletalAnimation(const FPhysicsControlAgentJoint& Joint) const
{
	FPhysicsControlData Data;
	return this->PhysicsControl && this->PhysicsControl->GetControlData(Joint.ControlName, Data) && Data.bUseSkeletalAnimation;
}

FQuat UPhysicsControlAgentComponent::NormalizedTargetToBodyRotation(const FPhysicsControlAgentJoint& Joint, const FVector& NormalizedTarget) const
{
	const FVector Degrees = NormalizedTarget * Joint.MaxAnglesDegrees;
	const FQuat Offset = JointFrames::MakeConstraintRotation(Degrees.X, Degrees.Y, Degrees.Z);
	if (this->UsesSkeletalAnimation(Joint))
	{
		return JointFrames::AnimationOffsetToBodyRotation(Joint.ChildFrame, Offset);
	}
	return JointFrames::ConstraintToBodyRotation(Joint.ChildFrame, Joint.ParentFrame, Joint.ReferenceConstraintRotation * Offset);
}

FVector UPhysicsControlAgentComponent::GetTargetAnglesDegrees(const FPhysicsControlAgentJoint& Joint) const
{
	FPhysicsControlTarget Target;
	if (!this->PhysicsControl->GetControlTarget(Joint.ControlName, Target))
	{
		return FVector::ZeroVector;
	}
	const FQuat TargetBody = Target.TargetOrientation.Quaternion();
	const FQuat TargetConstraint = this->UsesSkeletalAnimation(Joint)
		? JointFrames::BodyRotationToAnimationOffset(Joint.ChildFrame, TargetBody)
		: (Joint.ReferenceConstraintRotation.Inverse() * JointFrames::BodyToConstraintRotation(Joint.ChildFrame, Joint.ParentFrame, TargetBody)).GetNormalized();
	return AnglesToDegrees(JointFrames::GetConstraintAngles(TargetConstraint));
}

void UPhysicsControlAgentComponent::ApplyTarget(const FPhysicsControlAgentJoint& Joint, const FVector& NormalizedTarget)
{
	// UE's orientation setter also overwrites angular velocity and the control point flag.
	FPhysicsControlTarget Target;
	if (this->PhysicsControl->GetControlTarget(Joint.ControlName, Target))
	{
		Target.TargetOrientation = this->NormalizedTargetToBodyRotation(Joint, NormalizedTarget).Rotator();
#if UE_VERSION_OLDER_THAN(5, 7, 0)
		this->PhysicsControl->SetControlTarget(Joint.ControlName, Target, /*bEnableControl=*/false);
#else
		this->PhysicsControl->SetControlTarget(Joint.ControlName, Target, /*bEnableControl=*/false, true, false);
#endif
	}
}

void UPhysicsControlAgentComponent::ResetControlTargets()
{
	if (!this->PhysicsControl || !this->bAgentInitialized)
	{
		return;
	}
	this->LastActions.Init(FVector::ZeroVector, this->Joints.Num());
	this->CurrentTargets.Init(FVector::ZeroVector, this->Joints.Num());
	for (const FPhysicsControlAgentJoint& Joint : this->Joints)
	{
		this->ApplyTarget(Joint, FVector::ZeroVector);
		if (this->bStrengthActions)
		{
			SetAngularStrengthMultiplier(*this->PhysicsControl, Joint.ControlName, 1.0f);
		}
	}
}

void UPhysicsControlAgentComponent::AppendRotation6D(const FQuat& Rotation, TArray<float>& Out)
{
	AppendVector(Rotation.GetAxisX(), Out);
	AppendVector(Rotation.GetAxisY(), Out);
}

void UPhysicsControlAgentComponent::Define_Implementation(FInteractionDefinition& OutInteractionDefinition)
{
	if (!this->CheckInitialized(TEXT("Define")))
	{
		return;
	}

	FDictSpace ObsSpace;
	if (this->HasFlag(EPhysicsControlObservationFlags::Root))
	{
		ObsSpace.Spaces.Add(RootKey, MakeUnboundedBoxSpace(RootObservationSize));
	}

	// Each enabled joint observation has one value per unlocked axis of the joint.
	int32 ValuesPerAxis = 0;
	ValuesPerAxis += this->HasFlag(EPhysicsControlObservationFlags::JointPose) ? 1 : 0;
	ValuesPerAxis += this->HasFlag(EPhysicsControlObservationFlags::JointVelocity) ? 1 : 0;
	ValuesPerAxis += this->HasFlag(EPhysicsControlObservationFlags::ControlTarget) ? 1 : 0;
	int32 TotalActionDims = 0;
	for (const FPhysicsControlAgentJoint& Joint : this->Joints)
	{
		if (ValuesPerAxis > 0)
		{
			ObsSpace.Spaces.Add(Joint.ControlName.ToString(), MakeUnboundedBoxSpace(ValuesPerAxis * Joint.GetNumActionDims()));
		}
		TotalActionDims += Joint.GetNumActionDims();
	}
	if (this->HasFlag(EPhysicsControlObservationFlags::PreviousAction))
	{
		ObsSpace.Spaces.Add(PreviousActionKey, MakeUnitBoxSpace(TotalActionDims));
	}
	if (this->HasFlag(EPhysicsControlObservationFlags::KeyBodies) && !this->KeyBodies.IsEmpty())
	{
		ObsSpace.Spaces.Add(KeyBodiesKey, MakeUnboundedBoxSpace(KeyBodyObservationSize * this->KeyBodies.Num()));
	}
	FDictSpace ActionSpace;
	for (const FPhysicsControlAgentJoint& Joint : this->Joints)
	{
		ActionSpace.Spaces.Add(ActionPrefix + Joint.ControlName.ToString(), MakeUnitBoxSpace(Joint.GetNumActionDims()));
		if (this->bStrengthActions)
		{
			ActionSpace.Spaces.Add(StrengthPrefix + Joint.ControlName.ToString(), MakeUnitBoxSpace(1));
		}
	}

	OutInteractionDefinition.ObsSpaceDefn = TInstancedStruct<FSpace>::Make<FDictSpace>(ObsSpace);
	OutInteractionDefinition.ActionSpaceDefn = TInstancedStruct<FSpace>::Make<FDictSpace>(ActionSpace);
}

void UPhysicsControlAgentComponent::Observe_Implementation(FInstancedStruct& OutObservations)
{
	if (!this->CheckInitialized(TEXT("Observe")))
	{
		return;
	}

	FDictPoint Dict;
	auto AddBox = [this, &Dict](const FString& Key, TArray<float>& Values)
	{
		for (float& Value : Values)
		{
			Value = FMath::IsFinite(Value) ? FMath::Clamp(Value, -this->ObservationClamp, this->ObservationClamp) : 0.0f;
		}
		Dict.Points.Add(Key, TInstancedStruct<FPoint>::Make<FBoxPoint>(FBoxPoint(Values)));
	};

	const FTransform RootTM = this->GetRootWorldTransform();
	const FQuat RootQ = RootTM.GetRotation();
	const FQuat FrameQ = this->GetObservationFrameRotation(RootQ);
	const FVector RootLinearVelocity = this->SkeletalMesh->GetPhysicsLinearVelocity(this->ResolvedRootBone);

	if (this->HasFlag(EPhysicsControlObservationFlags::Root))
	{
		const FVector RootLocation = RootTM.GetLocation();
		double Height = RootLocation.Z;
		const AActor* Owner = this->GetOwner();
		if (this->HeightMode == EPhysicsControlHeightMode::RelativeToOwner && Owner)
		{
			Height -= Owner->GetActorLocation().Z;
		}

		// The heading frame drops yaw. The body frame keeps the full world orientation, as the frame is the root itself.
		const FQuat Orientation = this->ObservationFrame == EPhysicsControlObservationFrame::Heading ? FrameQ.Inverse() * RootQ : RootQ;
		TArray<float> Values;
		Values.Reserve(RootObservationSize);
		Values.Add(static_cast<float>(Height * this->DistanceScale));
		AppendRotation6D(Orientation, Values);
		AppendVector(FrameQ.UnrotateVector(RootLinearVelocity) * this->DistanceScale, Values);
		AppendVector(FrameQ.UnrotateVector(this->SkeletalMesh->GetPhysicsAngularVelocityInRadians(this->ResolvedRootBone)), Values);
		AddBox(RootKey, Values);
	}

	const bool bPose = this->HasFlag(EPhysicsControlObservationFlags::JointPose);
	const bool bVelocity = this->HasFlag(EPhysicsControlObservationFlags::JointVelocity);
	const bool bTarget = this->HasFlag(EPhysicsControlObservationFlags::ControlTarget);
	if (bPose || bVelocity || bTarget)
	{
		for (const FPhysicsControlAgentJoint& Joint : this->Joints)
		{
			TArray<float> Values;
			Values.Reserve(3 * Joint.GetNumActionDims());
			const FQuat ParentQ = this->GetBodyWorldTransform(Joint.ParentBone).GetRotation();

			if (bPose)
			{
				// Joint angles (radians) relative to the reference pose, in the constraint frames, so zero matches a zero action.
				const FQuat ChildQ = this->GetBodyWorldTransform(Joint.ChildBone).GetRotation();
				const FQuat Measured = JointFrames::BodyToConstraintRotation(Joint.ChildFrame, Joint.ParentFrame, ParentQ.Inverse() * ChildQ);
				const FVector Degrees = AnglesToDegrees(JointFrames::GetConstraintAngles((Joint.ReferenceConstraintRotation.Inverse() * Measured).GetNormalized()));
				AppendActiveAxes(Joint, Degrees * FMath::DegreesToRadians(1.0), Values);
			}

			if (bVelocity)
			{
				// Relative angular velocity (rad/s): world to the parent body, then to the constraint frame.
				const FVector RelativeWorld =
					this->SkeletalMesh->GetPhysicsAngularVelocityInRadians(Joint.ChildBone) - this->SkeletalMesh->GetPhysicsAngularVelocityInRadians(Joint.ParentBone);
				const FVector RelativeConstraint = Joint.ParentFrame.UnrotateVector(ParentQ.UnrotateVector(RelativeWorld));
				AppendActiveAxes(Joint, JointFrames::ToJointRates(RelativeConstraint), Values);
			}

			if (bTarget)
			{
				AppendActiveAxes(Joint, this->GetTargetAnglesDegrees(Joint) * FMath::DegreesToRadians(1.0), Values);
			}

			AddBox(Joint.ControlName.ToString(), Values);
		}
	}

	if (this->HasFlag(EPhysicsControlObservationFlags::PreviousAction))
	{
		TArray<float> Values;
		for (int32 JointIndex = 0; JointIndex < this->Joints.Num(); ++JointIndex)
		{
			AppendActiveAxes(this->Joints[JointIndex], this->LastActions.IsValidIndex(JointIndex) ? this->LastActions[JointIndex] : FVector::ZeroVector, Values);
		}
		AddBox(PreviousActionKey, Values);
	}

	if (this->HasFlag(EPhysicsControlObservationFlags::KeyBodies) && !this->KeyBodies.IsEmpty())
	{
		TArray<float> Values;
		Values.Reserve(KeyBodyObservationSize * this->KeyBodies.Num());
		for (const FName& Bone : this->KeyBodies)
		{
			const FVector Offset = this->GetBodyWorldTransform(Bone).GetLocation() - RootTM.GetLocation();
			const FVector RelativeVelocity = this->SkeletalMesh->GetPhysicsLinearVelocity(Bone) - RootLinearVelocity;
			AppendVector(FrameQ.UnrotateVector(Offset) * this->DistanceScale, Values);
			AppendVector(FrameQ.UnrotateVector(RelativeVelocity) * this->DistanceScale, Values);
		}
		AddBox(KeyBodiesKey, Values);
	}

	OutObservations.InitializeAs<FDictPoint>(Dict);
}

void UPhysicsControlAgentComponent::Act_Implementation(const FInstancedStruct& InAction)
{
	if (!this->CheckInitialized(TEXT("Act")) || this->Status != EAgentStatus::Running)
	{
		return;
	}

	const FDictPoint* Action = InAction.GetPtr<FDictPoint>();
	if (!Action)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Error, "{0}: Act() expected an FDictPoint action.", this->GetReadableName());
		return;
	}

	for (int32 JointIndex = 0; JointIndex < this->Joints.Num(); ++JointIndex)
	{
		const FPhysicsControlAgentJoint& Joint = this->Joints[JointIndex];
		const FString JointKey = Joint.ControlName.ToString();
		const TInstancedStruct<FPoint>* JointAction = Action->Points.Find(ActionPrefix + JointKey);
		const FBoxPoint* Box = JointAction ? JointAction->GetPtr<FBoxPoint>() : nullptr;
		if (!Box || Box->Values.Num() != Joint.GetNumActionDims())
		{
			UE_LOGFMT(LogScholaPhysicsControl, Warning, "{0}: Missing or malformed action for joint {1}.", this->GetReadableName(), JointKey);
			continue;
		}

		// Expand the active axes back into (Twist, Swing1, Swing2); locked axes stay at zero.
		int32 ValueIndex = 0;
		auto NextValue = [&Box, &ValueIndex](bool bActive) -> double
		{
			return bActive ? FMath::Clamp(Box->Values[ValueIndex++], -1.0f, 1.0f) : 0.0;
		};
		// Evaluated as separate statements: argument evaluation order is unspecified in C++.
		const double NormTwist = NextValue(Joint.bTwistActive);
		const double NormSwing1 = NextValue(Joint.bSwing1Active);
		const double NormSwing2 = NextValue(Joint.bSwing2Active);
		const FVector Normalized(NormTwist, NormSwing1, NormSwing2);
		this->LastActions[JointIndex] = Normalized;

		const FVector Desired = this->ActionMode == EPhysicsControlActionMode::Incremental
			? (this->CurrentTargets[JointIndex] + Normalized * this->IncrementalStepFraction).BoundToBox(FVector(-1.0), FVector(1.0))
			: Normalized;
		this->CurrentTargets[JointIndex] = FMath::Lerp(Desired, this->CurrentTargets[JointIndex], static_cast<double>(this->ActionSmoothing));
		this->ApplyTarget(Joint, this->CurrentTargets[JointIndex]);

		if (this->bStrengthActions)
		{
			const TInstancedStruct<FPoint>* StrengthAction = Action->Points.Find(StrengthPrefix + JointKey);
			const FBoxPoint* StrengthBox = StrengthAction ? StrengthAction->GetPtr<FBoxPoint>() : nullptr;
			if (StrengthBox && StrengthBox->Values.Num() == 1)
			{
				const float Alpha = 0.5f * (FMath::Clamp(StrengthBox->Values[0], -1.0f, 1.0f) + 1.0f);
				SetAngularStrengthMultiplier(*this->PhysicsControl, Joint.ControlName, FMath::Lerp(this->MinStrengthMultiplier, this->MaxStrengthMultiplier, Alpha));
			}
			else
			{
				UE_LOGFMT(LogScholaPhysicsControl, Warning, "{0}: Missing or malformed strength action for joint {1}.", this->GetReadableName(), JointKey);
			}
		}
	}
}

#if WITH_EDITOR
void UPhysicsControlAgentComponent::PreviewJoints()
{
	// Controls only exist at runtime, so preview the mesh the Physics Control component is attached to.
	AActor* Owner = this->GetOwner();
	const USceneComponent* Control = Cast<USceneComponent>(this->PhysicsControlReference.GetComponent(Owner));
	if (!Control && Owner)
	{
		Control = Owner->FindComponentByClass<UPhysicsControlComponent>();
	}
	const USkeletalMeshComponent* Mesh = Control ? Cast<USkeletalMeshComponent>(Control->GetAttachParent()) : nullptr;
	if (!Mesh && Owner)
	{
		Mesh = Owner->FindComponentByClass<USkeletalMeshComponent>();
	}
	const USkeletalMesh* MeshAsset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	const UPhysicsAsset* PhysicsAsset = Mesh ? Mesh->GetPhysicsAsset() : nullptr;
	if (!MeshAsset || !PhysicsAsset)
	{
		UE_LOGFMT(LogScholaPhysicsControl, Warning, "{0}: PreviewJoints needs a placed actor whose skeletal mesh has a mesh asset and a physics asset.", this->GetReadableName());
		return;
	}

	UE_LOGFMT(LogScholaPhysicsControl, Display, "{0}: joints from physics asset {1}, assuming every constraint has a parent-space control in JointControlSets:", this->GetReadableName(), PhysicsAsset->GetName());
	int32 NumJoints = 0;
	int32 NumLocked = 0;
	int32 TotalDims = 0;
	for (const UPhysicsConstraintTemplate* Template : PhysicsAsset->ConstraintSetup)
	{
		if (!Template)
		{
			continue;
		}
		const FConstraintInstance& Constraint = Template->DefaultInstance;
		FPhysicsControlAgentJoint Joint;
		Joint.ChildBone = Constraint.ConstraintBone1;
		Joint.ParentBone = Constraint.ConstraintBone2;
		InferActiveAxes(Joint, &Constraint);
		Joint.MaxAnglesDegrees = this->GetMaxAngles(Joint, &Constraint);
		const int32 Dims = Joint.GetNumActionDims();
		if (Dims == 0)
		{
			++NumLocked;
			continue;
		}
		++NumJoints;
		TotalDims += Dims;
		UE_LOGFMT(LogScholaPhysicsControl, Display, "  {0} (parent {1}): {2} axes [{3}{4}{5}], max angles {6}",
			Joint.ChildBone.ToString(), Joint.ParentBone.ToString(), Dims,
			Joint.bTwistActive ? TEXT("Twist ") : TEXT(""), Joint.bSwing1Active ? TEXT("Swing1 ") : TEXT(""), Joint.bSwing2Active ? TEXT("Swing2") : TEXT(""),
			Joint.MaxAnglesDegrees.ToCompactString());
	}
	UE_LOGFMT(LogScholaPhysicsControl, Display, "{0}: {1} joints, {2} action values{3}, {4} fully locked constraints not exposed.",
		this->GetReadableName(), NumJoints, TotalDims, this->bStrengthActions ? TEXT(" plus one strength action per joint") : TEXT(""), NumLocked);
}

EDataValidationResult UPhysicsControlAgentComponent::IsDataValid(FDataValidationContext& Context) const
{
	EDataValidationResult Result = Super::IsDataValid(Context);
	auto AddError = [&Context, &Result](const TCHAR* Message)
	{
		Context.AddError(FText::FromString(Message));
		Result = EDataValidationResult::Invalid;
	};
	if (this->bStrengthActions && this->MinStrengthMultiplier > this->MaxStrengthMultiplier)
	{
		AddError(TEXT("MinStrengthMultiplier is greater than MaxStrengthMultiplier."));
	}
	if (this->ActionMode == EPhysicsControlActionMode::Incremental && this->IncrementalStepFraction <= 0.0f)
	{
		AddError(TEXT("ActionMode is Incremental but IncrementalStepFraction is zero, so actions would have no effect."));
	}
	if (this->HasFlag(EPhysicsControlObservationFlags::KeyBodies) && this->KeyBodies.IsEmpty())
	{
		Context.AddWarning(FText::FromString(TEXT("The KeyBodies observation is enabled but KeyBodies is empty.")));
	}
	return Result;
}
#endif
