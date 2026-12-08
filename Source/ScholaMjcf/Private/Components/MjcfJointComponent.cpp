// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Components/MjcfJointComponent.h"
#include "Chaos/ChaosConstraintSettings.h"
#include "Physics/MjcfConversion.h"
#include "Physics/PhysicsInterfaceCore.h"
#include "PhysicsEngine/BodyInstance.h"

namespace
{
	/**
	 * Dry friction is a damper strong enough to stop the joint that can't push harder than the friction force. This is the
	 * speed, in radians or meters per second, at which it reaches that force. A joint that friction should hold still creeps
	 * at a fraction of this speed instead: the fraction of the friction force that it takes to hold it.
	 */
	constexpr double FrictionSlipSpeed = 0.001;

	/**
	 * When the middle of a body's three turns is this close to a quarter turn (as the cosine of its angle), the other two are
	 * about nearly the same axis, and how fast each turns can't be told apart.
	 */
	constexpr double GimbalLimit = 0.01;

	/** Keep quaternion drive errors short of the half-turn where Chaos can choose the opposite direction. */
	constexpr double MaxLimitedTwistError = 3.0;

	bool IsLinear(EMjcfJointAxis Axis)
	{
		return Axis == EMjcfJointAxis::LinearX || Axis == EMjcfJointAxis::LinearY || Axis == EMjcfJointAxis::LinearZ;
	}

	bool IsHinge(EMjcfJointAxis Axis)
	{
		return Axis == EMjcfJointAxis::Twist || Axis == EMjcfJointAxis::Swing1 || Axis == EMjcfJointAxis::Swing2;
	}

	/** Returns the constraint axis a joint slides along or turns about. Ball joints have none. */
	EAxis::Type FrameAxis(EMjcfJointAxis Axis)
	{
		switch (Axis)
		{
			case EMjcfJointAxis::LinearX:
			case EMjcfJointAxis::Twist:
				return EAxis::X;
			case EMjcfJointAxis::LinearY:
			case EMjcfJointAxis::Swing2:
				return EAxis::Y;
			default:
				return EAxis::Z;
		}
	}

	/** Returns 0, 1, or 2 for the X, Y, or Z axis. */
	int32 AxisIndex(EAxis::Type Axis)
	{
		return Axis == EAxis::X ? 0 : Axis == EAxis::Y ? 1 : 2;
	}

	FVector UnitVector(int32 Axis)
	{
		FVector Vector = FVector::ZeroVector;
		Vector[Axis] = 1;
		return Vector;
	}

	/**
	 * Unreal multiplies angular drive strengths by these before they reach the physics engine, to match its previous engine.
	 * Dividing by them first keeps the stiffness and damping that MuJoCo specifies.
	 */
	float AngularStiffness(double NewtonMetersPerRadian)
	{
		return float(FMjcfConversion::ConvertTorque(NewtonMetersPerRadian) / Chaos::ConstraintSettings::AngularDriveStiffnessScale());
	}

	float AngularDamping(double NewtonMeterSecondsPerRadian)
	{
		return float(FMjcfConversion::ConvertTorque(NewtonMeterSecondsPerRadian) / Chaos::ConstraintSettings::AngularDriveDampingScale());
	}

	/** Turns every drive off and sets up the way this component uses drives. */
	void ResetDrives(FConstraintProfileProperties& Profile)
	{
		FLinearDriveConstraint& Linear = Profile.LinearDrive;
		FAngularDriveConstraint& Angular = Profile.AngularDrive;
		Linear = FLinearDriveConstraint();
		Angular = FAngularDriveConstraint();
		// A new drive has Unreal's default stiffness and damping rather than none.
		for (FConstraintDrive* Drive : { &Linear.XDrive, &Linear.YDrive, &Linear.ZDrive, &Angular.TwistDrive, &Angular.SwingDrive, &Angular.SlerpDrive })
		{
			Drive->Stiffness = 0;
			Drive->Damping = 0;
			Drive->MaxForce = 0;
		}
		// Force mode takes stiffness and damping as written; Unreal's default scales them by the bodies' mass.
		Linear.bAccelerationMode = false;
		Angular.bAccelerationMode = false;
		Angular.AngularDriveMode = EAngularDriveMode::TwistAndSwing;
	}

	/**
	 * Makes Drive a spring, a damper, or both. Unreal's linear stiffness and damping have the same values as N/m and N·s/m.
	 * Both swing axes share one drive, so a drive that is already set up keeps the stronger of its settings.
	 */
	void SetDrive(FConstraintDrive& Drive, float Stiffness, float Damping, float MaxForce)
	{
		Drive.Stiffness = FMath::Max(Drive.Stiffness, Stiffness);
		Drive.Damping = FMath::Max(Drive.Damping, Damping);
		Drive.MaxForce = FMath::Max(Drive.MaxForce, MaxForce);
		Drive.bEnablePositionDrive = Drive.Stiffness > 0;
		Drive.bEnableVelocityDrive = Drive.Damping > 0;
	}

	/**
	 * Returns the position that a joint's spring and its position actuators pull it toward together. Each pushes with a
	 * constant minus a stiffness times the position, which add up to one spring that is relaxed at this position.
	 */
	double SpringTarget(const FMjcfImportedJoint& Joint)
	{
		const double Stiffness = Joint.Stiffness + Joint.ActuatorStiffness;
		if (Stiffness <= 0)
		{
			return Joint.Reference;
		}
		const double ActuatorForce = Joint.ActuatorStiffness > 0 ? Joint.ActuatorForce : 0;
		return (Joint.Stiffness * Joint.SpringRef + ActuatorForce) / Stiffness;
	}
} // namespace

UMjcfJointComponent::UMjcfJointComponent()
{
	// Tick before physics only when applying a motor's force or tracking a moving drive target. See UpdateDrives.
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = false;
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
}

TArray<FName> UMjcfJointComponent::GetJointNames() const
{
	TArray<FName> Names;
	for (const FMjcfImportedJoint& Joint : Joints)
	{
		Names.Add(Joint.Name);
	}
	return Names;
}

double UMjcfJointComponent::GetJointPosition(FName JointName) const
{
	const int32 Index = FindJoint(JointName);
	return Index == INDEX_NONE ? 0 : GetPosition(Index);
}

double UMjcfJointComponent::GetJointVelocity(FName JointName) const
{
	const int32 Index = FindJoint(JointName);
	return Index == INDEX_NONE ? 0 : GetVelocity(Index);
}

int32 UMjcfJointComponent::FindJoint(FName JointName) const
{
	return Joints.IndexOfByPredicate([JointName](const FMjcfImportedJoint& Joint) { return Joint.Name == JointName; });
}

double UMjcfJointComponent::GetPosition(int32 JointIndex) const
{
	const FMjcfImportedJoint& Joint = Joints[JointIndex];
	const FTransform Pose = GetFrameTransform(EConstraintFrame::Frame1).GetRelativeTransform(GetFileFrameTransform());
	if (IsLinear(Joint.Axis))
	{
		return Joint.InitialPosition + Joint.Direction * Pose.GetTranslation().GetComponentForAxis(FrameAxis(Joint.Axis)) / FMjcfConversion::CentimetersPerMeter;
	}
	if (Joint.Axis == EMjcfJointAxis::Ball)
	{
		return Pose.GetRotation().GetAngle();
	}
	const FTurns Turns = GetTurns(Pose.GetRotation());
	const int32 Turn = Turns.Find(JointIndex);
	// Mirroring Y to reach Unreal's axes reverses the sense of every rotation, hence the minus sign.
	return Turn == INDEX_NONE ? Joint.InitialPosition : Joint.InitialPosition - Joint.Direction * Turns.Angles[Turn];
}

double UMjcfJointComponent::GetVelocity(int32 JointIndex) const
{
	const FMjcfImportedJoint& Joint = Joints[JointIndex];
	const FBodyInstance* Body = GetBodyInstance(EConstraintFrame::Frame1);
	const FBodyInstance* Parent = GetBodyInstance(EConstraintFrame::Frame2);
	if (!Body || !Body->IsValidBodyInstance())
	{
		return 0;
	}
	const bool bParentMoves = Parent && Parent->IsValidBodyInstance();
	const FTransform BodyFrame = GetFrameTransform(EConstraintFrame::Frame1);
	const FTransform FileFrame = GetFileFrameTransform();
	if (IsLinear(Joint.Axis))
	{
		const FVector Point = BodyFrame.GetTranslation();
		const FVector Velocity = Body->GetUnrealWorldVelocityAtPoint(Point) - (bParentMoves ? Parent->GetUnrealWorldVelocityAtPoint(Point) : FVector::ZeroVector);
		const FVector Direction = FileFrame.GetUnitAxis(FrameAxis(Joint.Axis));
		return Joint.Direction * FVector::DotProduct(Velocity, Direction) / FMjcfConversion::CentimetersPerMeter;
	}
	const FVector Velocity = Body->GetUnrealWorldAngularVelocityInRadians() - (bParentMoves ? Parent->GetUnrealWorldAngularVelocityInRadians() : FVector::ZeroVector);
	if (Joint.Axis == EMjcfJointAxis::Ball)
	{
		return Velocity.Size();
	}
	const FTurns Turns = GetTurns(BodyFrame.GetRelativeTransform(FileFrame).GetRotation());
	const int32 Turn = Turns.Find(JointIndex);
	return Turn == INDEX_NONE ? 0 : -Joint.Direction * FVector::DotProduct(FileFrame.InverseTransformVectorNoScale(Velocity), Turns.Reciprocals[Turn]);
}

void UMjcfJointComponent::SetActuation(int32 JointIndex, double Stiffness, double Damping, double Force, double MaxForce)
{
	FMjcfImportedJoint& Joint = Joints[JointIndex];
	Joint.ActuatorStiffness = Stiffness;
	Joint.ActuatorDamping = Damping;
	Joint.ActuatorForce = Force;
	Joint.ActuatorMaxForce = MaxForce;
	UpdateDrives();

	// A body that has come to rest is asleep and would ignore the new drive.
	if (FBodyInstance* Body = GetBodyInstance(EConstraintFrame::Frame1))
	{
		Body->WakeInstance();
	}
}

void UMjcfJointComponent::InitializeComponent()
{
	// Unreal creates the constraint from its profile, so the drives go there first.
	UpdateDrives();
	Super::InitializeComponent();
	FileFrame2 = ConstraintInstance.GetRefFrame(EConstraintFrame::Frame2);
	if (!ConstraintInstance.IsValidConstraintInstance())
	{
		return;
	}

	// Unreal created the constraint with its two frames together at the pose in the MJCF file. Moving the parent's frame to
	// where the body's frame is when every joint is at its Reference puts the limits, which are equal both ways, in place.
	const FTransform Moved = PoseAt([](const FMjcfImportedJoint& Joint) { return Joint.InitialPosition - Joint.Reference; });
	ConstraintInstance.SetRefFrame(EConstraintFrame::Frame2, Moved.Inverse() * ConstraintInstance.GetRefFrame(EConstraintFrame::Frame2));
	InitFriction();
	UpdateDrives();
}

void UMjcfJointComponent::OnUnregister()
{
	FrictionConstraint.TermConstraint();
	Super::OnUnregister();
}

void UMjcfJointComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	FBodyInstance* Body = GetBodyInstance(EConstraintFrame::Frame1);
	FBodyInstance* Parent = GetBodyInstance(EConstraintFrame::Frame2);
	if (!Body || !Body->IsValidBodyInstance())
	{
		return;
	}
	if (bTrackLimitedTwistTarget)
	{
		ConstraintInstance.SetAngularOrientationTarget(GetLimitedTwistTarget());
	}
	if (!Joints.ContainsByPredicate([](const FMjcfImportedJoint& Joint) { return Joint.DirectForce != 0; }))
	{
		return;
	}
	const FTransform Frame = GetFileFrameTransform();
	const FTurns Turns = GetTurns(GetFrameTransform(EConstraintFrame::Frame1).GetRelativeTransform(Frame).GetRotation());
	for (int32 Index = 0; Index < Joints.Num(); ++Index)
	{
		const FMjcfImportedJoint& Joint = Joints[Index];
		if (Joint.DirectForce == 0 || Joint.Axis == EMjcfJointAxis::Ball)
		{
			continue;
		}
		// The force pushes the body one way and its parent the other. Unreal applies it on every substep of this frame.
		if (IsLinear(Joint.Axis))
		{
			const FVector Force = Joint.Direction * FMjcfConversion::ConvertForce(Joint.DirectForce) * Frame.GetUnitAxis(FrameAxis(Joint.Axis));
			Body->AddForce(Force);
			if (Parent && Parent->IsValidBodyInstance())
			{
				Parent->AddForce(-Force);
			}
		}
		else if (const int32 Turn = Turns.Find(Index); Turn != INDEX_NONE)
		{
			// Along the reciprocal axis, the torque turns this joint alone, as a motor does in MuJoCo.
			const FVector Direction = Frame.TransformVectorNoScale(Turns.Reciprocals[Turn]);
			const FVector Torque = -Joint.Direction * FMjcfConversion::ConvertTorque(Joint.DirectForce) * Direction;
			Body->AddTorqueInRadians(Torque);
			if (Parent && Parent->IsValidBodyInstance())
			{
				Parent->AddTorqueInRadians(-Torque);
			}
		}
	}
}

void UMjcfJointComponent::UpdateDrives()
{
	ResetDrives(ConstraintInstance.ProfileInstance);
	FLinearDriveConstraint& Linear = ConstraintInstance.ProfileInstance.LinearDrive;
	FAngularDriveConstraint& Angular = ConstraintInstance.ProfileInstance.AngularDrive;

	bool bHasDirectForce = false;
	for (FMjcfImportedJoint& Joint : Joints)
	{
		// The joint's own spring and damper and those of its actuators add up to one spring and one damper.
		const double Stiffness = Joint.Stiffness + Joint.ActuatorStiffness;
		const double Damping = Joint.Damping + Joint.ActuatorDamping;

		// What is left of the actuators is a force that doesn't depend on the joint. For a position actuator, it moves the
		// position the spring pulls toward. For a velocity actuator, it sets the speed the damper pulls toward. A motor has
		// neither, so Tick applies its force directly.
		const bool bPositionActuator = Joint.ActuatorStiffness > 0;
		const bool bVelocityActuator = !bPositionActuator && Joint.ActuatorDamping > 0;
		const double PositionTarget = SpringTarget(Joint);
		const double VelocityTarget = bVelocityActuator ? Joint.ActuatorForce / Damping : 0;
		Joint.DirectForce = bPositionActuator || bVelocityActuator ? 0 : Joint.ActuatorForce;
		bHasDirectForce |= Joint.DirectForce != 0;

		const EAxis::Type Axis = FrameAxis(Joint.Axis);
		if (IsLinear(Joint.Axis))
		{
			FConstraintDrive& Drive = Axis == EAxis::X ? Linear.XDrive : Axis == EAxis::Y ? Linear.YDrive : Linear.ZDrive;
			SetDrive(Drive, float(Stiffness), float(Damping), float(FMjcfConversion::ConvertForce(Joint.ActuatorMaxForce)));
			Linear.PositionTarget.SetComponentForAxis(Axis, Joint.Direction * (PositionTarget - Joint.Reference) * FMjcfConversion::CentimetersPerMeter);
			Linear.VelocityTarget.SetComponentForAxis(Axis, Joint.Direction * VelocityTarget * FMjcfConversion::CentimetersPerMeter);
			continue;
		}

		const float MaxTorque = float(FMjcfConversion::ConvertTorque(Joint.ActuatorMaxForce));
		if (Joint.Axis == EMjcfJointAxis::Ball || Joint.Axis == EMjcfJointAxis::Twist)
		{
			SetDrive(Angular.TwistDrive, AngularStiffness(Stiffness), AngularDamping(Damping), MaxTorque);
		}
		if (Joint.Axis != EMjcfJointAxis::Twist)
		{
			// Unreal has one drive for both swing axes, so two joints that swing share the stronger settings.
			SetDrive(Angular.SwingDrive, AngularStiffness(Stiffness), AngularDamping(Damping), MaxTorque);
		}
		if (Joint.Axis != EMjcfJointAxis::Ball)
		{
			// Unreal takes the target speed in revolutions per second.
			Angular.AngularVelocityTarget.SetComponentForAxis(Axis, -Joint.Direction * VelocityTarget / UE_DOUBLE_TWO_PI);
		}
	}
	// The spring of each hinge pulls toward its own angle; together they make one target orientation.
	const FTwistConstraint& Twist = ConstraintInstance.ProfileInstance.TwistLimit;
	bTrackLimitedTwistTarget = ConstraintInstance.IsValidConstraintInstance() && Joints.Num() == 1
		&& Joints[0].Axis == EMjcfJointAxis::Twist && Angular.TwistDrive.bEnablePositionDrive && Twist.TwistMotion == ACM_Limited
		&& FMath::Abs(SpringTarget(Joints[0]) - Joints[0].Reference) + FMath::DegreesToRadians(Twist.TwistLimitDegrees) > MaxLimitedTwistError;
	Angular.OrientationTarget = bTrackLimitedTwistTarget ? GetLimitedTwistTarget().Rotator()
		: PoseAt([](const FMjcfImportedJoint& Joint) { return SpringTarget(Joint) - Joint.Reference; }).Rotator();

	FPhysicsInterface::ExecuteOnUnbrokenConstraintReadWrite(ConstraintInstance.ConstraintHandle, [this](const FPhysicsConstraintHandle& Constraint)
	{
		FPhysicsInterface::UpdateLinearDrive_AssumesLocked(Constraint, ConstraintInstance.ProfileInstance.LinearDrive);
		FPhysicsInterface::UpdateAngularDrive_AssumesLocked(Constraint, ConstraintInstance.ProfileInstance.AngularDrive);
	});
	SetComponentTickEnabled(bHasDirectForce || bTrackLimitedTwistTarget);
}

FQuat UMjcfJointComponent::GetLimitedTwistTarget() const
{
	// A MuJoCo position actuator works on the signed joint coordinate. On a limited hinge, the shorter quaternion path
	// may point through a hard stop, e.g. when going from -1.6 to +1.6 rad. Move a temporary angular target along the
	// signed path and restore the actual target once Chaos can reach it without wrapping.
	const FMjcfImportedJoint& Joint = Joints[0];
	const double Position = GetPosition(0);
	const double Error = FMath::Clamp(SpringTarget(Joint) - Position, -MaxLimitedTwistError, MaxLimitedTwistError);
	return FQuat(FVector::XAxisVector, -Joint.Direction * (Position - Joint.Reference + Error));
}

void UMjcfJointComponent::InitFriction()
{
	if (!Joints.ContainsByPredicate([](const FMjcfImportedJoint& Joint) { return Joint.FrictionLoss > 0; }))
	{
		return;
	}

	// The main constraint's drives already stand for the springs, damping, and actuators, and a drive has only one force
	// limit, so friction gets a constraint of its own: free to move every way, with dampers that give way at the friction force.
	FrictionConstraint.CopyConstraintGeometryFrom(&ConstraintInstance);
	FrictionConstraint.SetLinearXMotion(LCM_Free);
	FrictionConstraint.SetLinearYMotion(LCM_Free);
	FrictionConstraint.SetLinearZMotion(LCM_Free);
	FrictionConstraint.SetAngularSwing1Motion(ACM_Free);
	FrictionConstraint.SetAngularSwing2Motion(ACM_Free);
	FrictionConstraint.SetAngularTwistMotion(ACM_Free);
	FrictionConstraint.ProfileInstance.bDisableCollision = ConstraintInstance.ProfileInstance.bDisableCollision;
	FrictionConstraint.ProfileInstance.bEnableProjection = false;

	ResetDrives(FrictionConstraint.ProfileInstance);
	FLinearDriveConstraint& Linear = FrictionConstraint.ProfileInstance.LinearDrive;
	FAngularDriveConstraint& Angular = FrictionConstraint.ProfileInstance.AngularDrive;
	for (const FMjcfImportedJoint& Joint : Joints)
	{
		if (Joint.FrictionLoss <= 0)
		{
			continue;
		}
		const double Damping = Joint.FrictionLoss / FrictionSlipSpeed;
		const EAxis::Type Axis = FrameAxis(Joint.Axis);
		if (IsLinear(Joint.Axis))
		{
			FConstraintDrive& Drive = Axis == EAxis::X ? Linear.XDrive : Axis == EAxis::Y ? Linear.YDrive : Linear.ZDrive;
			SetDrive(Drive, 0, float(Damping), float(FMjcfConversion::ConvertForce(Joint.FrictionLoss)));
			continue;
		}
		const float MaxTorque = float(FMjcfConversion::ConvertTorque(Joint.FrictionLoss));
		if (Joint.Axis == EMjcfJointAxis::Ball || Joint.Axis == EMjcfJointAxis::Twist)
		{
			SetDrive(Angular.TwistDrive, 0, AngularDamping(Damping), MaxTorque);
		}
		if (Joint.Axis != EMjcfJointAxis::Twist)
		{
			SetDrive(Angular.SwingDrive, 0, AngularDamping(Damping), MaxTorque);
		}
	}
	FrictionConstraint.InitConstraint(GetBodyInstance(EConstraintFrame::Frame1), GetBodyInstance(EConstraintFrame::Frame2), 1.0f, this);
}

FTransform UMjcfJointComponent::PoseAt(TFunctionRef<double(const FMjcfImportedJoint&)> Displacement) const
{
	FVector Translation = FVector::ZeroVector;
	FQuat Rotation = FQuat::Identity;
	for (const FMjcfImportedJoint& Joint : Joints)
	{
		if (Joint.Axis == EMjcfJointAxis::Ball)
		{
			continue;
		}
		const double Amount = Joint.Direction * Displacement(Joint);
		const FVector Axis = UnitVector(AxisIndex(FrameAxis(Joint.Axis)));
		if (IsLinear(Joint.Axis))
		{
			Translation += Amount * FMjcfConversion::CentimetersPerMeter * Axis;
		}
		else
		{
			// Mirroring Y to reach Unreal's axes reverses the sense of every rotation.
			Rotation *= FQuat(Axis, -Amount);
		}
	}
	return FTransform(Rotation, Translation);
}

int32 UMjcfJointComponent::FTurns::Find(int32 JointIndex) const
{
	for (int32 Turn = 0; Turn < 3; ++Turn)
	{
		if (Joints[Turn] == JointIndex)
		{
			return Turn;
		}
	}
	return INDEX_NONE;
}

UMjcfJointComponent::FTurns UMjcfJointComponent::GetTurns(const FQuat& Rotation) const
{
	// The hinges in the order MuJoCo applies them, then the axes that have none.
	FTurns Turns;
	int32 NumTurns = 0;
	bool bTaken[3] = {};
	for (int32 Index = 0; Index < Joints.Num() && NumTurns < 3; ++Index)
	{
		if (IsHinge(Joints[Index].Axis))
		{
			const int32 Axis = AxisIndex(FrameAxis(Joints[Index].Axis));
			Turns.Axes[NumTurns] = Axis;
			Turns.Joints[NumTurns++] = Index;
			bTaken[Axis] = true;
		}
	}
	for (int32 Axis = 0; Axis < 3 && NumTurns < 3; ++Axis)
	{
		if (!bTaken[Axis])
		{
			Turns.Axes[NumTurns++] = Axis;
		}
	}

	// Rotation is a turn about axis I, then J, then K, each about the axes as the turns before it left them. These are its
	// Tait-Bryan angles, read off its matrix, whose column C is where it takes axis C.
	const int32 I = Turns.Axes[0];
	const int32 J = Turns.Axes[1];
	const int32 K = Turns.Axes[2];
	const FVector Columns[3] = { Rotation.RotateVector(UnitVector(0)), Rotation.RotateVector(UnitVector(1)), Rotation.RotateVector(UnitVector(2)) };
	const auto Matrix = [&Columns](int32 Row, int32 Column) { return Columns[Column][Row]; };
	const double Sign = J == (I + 1) % 3 ? 1 : -1;
	const double First[3] = {
		FMath::Atan2(-Sign * Matrix(J, K), Matrix(K, K)),
		FMath::Asin(FMath::Clamp(Sign * Matrix(I, K), -1.0, 1.0)),
		FMath::Atan2(-Sign * Matrix(I, J), Matrix(I, I)),
	};
	// The same rotation with the middle turn past a quarter turn.
	const double Second[3] = { First[0] + UE_DOUBLE_PI, UE_DOUBLE_PI - First[1], First[2] + UE_DOUBLE_PI };

	// Of the two, the one nearer the middle of each joint's range, and no turn about the axes without a hinge. Each angle is
	// kept within half a turn of that, so a limited joint never wraps around.
	double Targets[3] = {};
	for (int32 Turn = 0; Turn < 3; ++Turn)
	{
		if (Turns.Joints[Turn] != INDEX_NONE)
		{
			const FMjcfImportedJoint& Joint = Joints[Turns.Joints[Turn]];
			Targets[Turn] = -Joint.Direction * (Joint.Reference - Joint.InitialPosition);
		}
	}
	const auto Distance = [&Targets](const double (&Angles)[3])
	{
		double Sum = 0;
		for (int32 Turn = 0; Turn < 3; ++Turn)
		{
			Sum += FMath::Square(FMath::UnwindRadians(Angles[Turn] - Targets[Turn]));
		}
		return Sum;
	};
	const double(&Angles)[3] = Distance(First) <= Distance(Second) ? First : Second;
	for (int32 Turn = 0; Turn < 3; ++Turn)
	{
		Turns.Angles[Turn] = Targets[Turn] + FMath::UnwindRadians(Angles[Turn] - Targets[Turn]);
	}

	// Each turn's axis, as the turns before it left it. The relative angular velocity is the sum of each turn's rate times its
	// axis, so the reciprocal axes, each perpendicular to the other two axes, pick out one rate each.
	const FQuat FirstTurn(UnitVector(I), Turns.Angles[0]);
	const FVector TurnAxes[3] = {
		UnitVector(I),
		FirstTurn.RotateVector(UnitVector(J)),
		(FirstTurn * FQuat(UnitVector(J), Turns.Angles[1])).RotateVector(UnitVector(K)),
	};
	const double Volume = FVector::DotProduct(TurnAxes[0], FVector::CrossProduct(TurnAxes[1], TurnAxes[2]));
	for (int32 Turn = 0; Turn < 3; ++Turn)
	{
		Turns.Reciprocals[Turn] = FMath::Abs(Volume) > GimbalLimit
			? FVector::CrossProduct(TurnAxes[(Turn + 1) % 3], TurnAxes[(Turn + 2) % 3]) / Volume
			: TurnAxes[Turn];
	}
	return Turns;
}

FTransform UMjcfJointComponent::GetFrameTransform(EConstraintFrame::Type Frame) const
{
	FTransform Body = GetBodyTransform(Frame);
	Body.RemoveScaling();
	return ConstraintInstance.GetRefFrame(Frame) * Body;
}

FTransform UMjcfJointComponent::GetFileFrameTransform() const
{
	FTransform Body = GetBodyTransform(EConstraintFrame::Frame2);
	Body.RemoveScaling();
	return FileFrame2 * Body;
}
