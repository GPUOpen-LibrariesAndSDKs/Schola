// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Mjcf/Builders/MjcfJointBuilder.h"
#include "Components/MjcfJointComponent.h"
#include "Model/MjcfModel.h"
#include "Physics/MjcfConversion.h"

namespace
{
	/** How far the cosine of the angle between two axes can be from 0 or 1 for them to count as perpendicular or parallel. */
	constexpr double AxisTolerance = 1e-3;

	/** How far apart, in meters, two hinges can be and still turn about the same point. */
	constexpr double PositionTolerance = 1e-6;

	/** Unreal's angular limits reach less than this far each way, in degrees. */
	constexpr double MaxAngularLimit = 180.0;

	FString JointName(const FMjcfJoint& Joint, const FString& BodyLabel, int32 Index)
	{
		return !Joint.Name.IsEmpty() ? Joint.Name : FString::Printf(TEXT("%s_joint%d"), *BodyLabel, Index + 1);
	}

	FMjcfImportedJoint MakeJoint(const FMjcfJoint& Joint, const FString& Name)
	{
		FMjcfImportedJoint Result;
		Result.Name = FName(*Name);
		Result.InitialPosition = Joint.Ref;
		Result.Reference = Joint.Ref;
		Result.Stiffness = Joint.Stiffness;
		Result.SpringRef = Joint.SpringRef;
		Result.Damping = Joint.Damping;
		Result.FrictionLoss = Joint.FrictionLoss;
		return Result;
	}

	void LockEverything(UMjcfJointComponent& Constraint)
	{
		Constraint.SetLinearXLimit(LCM_Locked, 0);
		Constraint.SetLinearYLimit(LCM_Locked, 0);
		Constraint.SetLinearZLimit(LCM_Locked, 0);
		Constraint.SetAngularTwistLimit(ACM_Locked, 0);
		Constraint.SetAngularSwing1Limit(ACM_Locked, 0);
		Constraint.SetAngularSwing2Limit(ACM_Locked, 0);

		// MuJoCo's limits are hard stops unless the model softens them; Unreal's default is a spring.
		FConstraintProfileProperties& Profile = Constraint.ConstraintInstance.ProfileInstance;
		Profile.LinearLimit.bSoftConstraint = false;
		Profile.TwistLimit.bSoftConstraint = false;
		Profile.ConeLimit.bSoftConstraint = false;
		// Moves the bodies back together when the solver leaves a joint pulled apart, which keeps long chains connected.
		Profile.bEnableProjection = true;
	}

	/** Frees or limits turning about a hinge's axis, or about every axis for a ball joint. */
	void SetAngularLimit(UMjcfJointComponent& Constraint, EMjcfJointAxis Axis, bool bLimited, double Degrees)
	{
		const EAngularConstraintMotion Motion = bLimited ? ACM_Limited : ACM_Free;
		if (Axis == EMjcfJointAxis::Twist || Axis == EMjcfJointAxis::Ball)
		{
			Constraint.SetAngularTwistLimit(Motion, float(Degrees));
		}
		if (Axis == EMjcfJointAxis::Swing1 || Axis == EMjcfJointAxis::Ball)
		{
			Constraint.SetAngularSwing1Limit(Motion, float(Degrees));
		}
		if (Axis == EMjcfJointAxis::Swing2 || Axis == EMjcfJointAxis::Ball)
		{
			Constraint.SetAngularSwing2Limit(Motion, float(Degrees));
		}
	}

	/** Frees or limits sliding along a slide's axis. How far a limited slide reaches is the same for every axis. */
	void SetLinearMotion(UMjcfJointComponent& Constraint, EMjcfJointAxis Axis, bool bLimited)
	{
		const ELinearConstraintMotion Motion = bLimited ? LCM_Limited : LCM_Free;
		switch (Axis)
		{
			case EMjcfJointAxis::LinearX:
				Constraint.ConstraintInstance.SetLinearXMotion(Motion);
				break;
			case EMjcfJointAxis::LinearY:
				Constraint.ConstraintInstance.SetLinearYMotion(Motion);
				break;
			default:
				Constraint.ConstraintInstance.SetLinearZMotion(Motion);
				break;
		}
	}

	FString SetUpBall(const FMjcfBody& Body, const FString& BodyLabel, UMjcfJointComponent& Constraint, FTransform& OutPlacement)
	{
		if (Body.Joints.Num() > 1)
		{
			return TEXT("a ball joint can't be combined with other joints");
		}
		const FMjcfJoint& Ball = Body.Joints[0];
		FMjcfImportedJoint& Joint = Constraint.Joints.Add_GetRef(MakeJoint(Ball, JointName(Ball, BodyLabel, 0)));
		Joint.Axis = EMjcfJointAxis::Ball;
		Joint.InitialPosition = 0;
		Joint.Reference = 0;

		// MuJoCo limits how far the ball turns away from its starting orientation, about any axis. Unreal limits swing and
		// twist separately, so each gets the same limit.
		const double Limit = FMath::RadiansToDegrees(Ball.Range.Y);
		const bool bLimited = Ball.bLimited && Limit < MaxAngularLimit;
		SetAngularLimit(Constraint, EMjcfJointAxis::Ball, bLimited, bLimited ? Limit : 0);
		OutPlacement.SetLocation(FMjcfConversion::ConvertPosition(Ball.Position));
		return FString();
	}

	FString SetUpHingesAndSlides(const FMjcfBody& Body, const FString& BodyLabel, UMjcfJointComponent& Constraint, FTransform& OutPlacement, TArray<FString>& OutWarnings)
	{
		// The constraint's X axis is the first hinge's axis, because twist, which is turning about X, is the rotation Unreal
		// handles best. Without a hinge it is the first slide's axis. Y is the first joint axis perpendicular to X.
		const FMjcfJoint* FirstHinge = Body.Joints.FindByPredicate([](const FMjcfJoint& Joint) { return Joint.Type == EMjcfJointType::Hinge; });
		const FMjcfJoint& First = FirstHinge ? *FirstHinge : Body.Joints[0];
		const FVector X = FMjcfConversion::ConvertDirection(First.Axis).GetSafeNormal();
		FVector Y = FVector::ZeroVector;
		for (const FMjcfJoint& Joint : Body.Joints)
		{
			const FVector Direction = FMjcfConversion::ConvertDirection(Joint.Axis).GetSafeNormal();
			if (FMath::Abs(FVector::DotProduct(Direction, X)) < AxisTolerance)
			{
				Y = (Direction - FVector::DotProduct(Direction, X) * X).GetSafeNormal();
				break;
			}
		}
		if (Y.IsZero())
		{
			FVector Unused;
			X.FindBestAxisVectors(Y, Unused);
		}
		const FVector Axes[3] = { X, Y, FVector::CrossProduct(X, Y) };
		OutPlacement = FTransform(FRotationMatrix::MakeFromXY(X, Y).ToQuat(), FMjcfConversion::ConvertPosition(First.Position));

		static const EMjcfJointAxis HingeAxes[3] = { EMjcfJointAxis::Twist, EMjcfJointAxis::Swing2, EMjcfJointAxis::Swing1 };
		static const EMjcfJointAxis SlideAxes[3] = { EMjcfJointAxis::LinearX, EMjcfJointAxis::LinearY, EMjcfJointAxis::LinearZ };
		double LinearLimit = 0;
		bool bHasHinge = false;
		for (int32 Index = 0; Index < Body.Joints.Num(); ++Index)
		{
			const FMjcfJoint& Source = Body.Joints[Index];
			const FString Name = JointName(Source, BodyLabel, Index);
			const bool bHinge = Source.Type == EMjcfJointType::Hinge;

			const FVector Direction = FMjcfConversion::ConvertDirection(Source.Axis).GetSafeNormal();
			int32 AxisIndex = INDEX_NONE;
			for (int32 Candidate = 0; Candidate < 3; ++Candidate)
			{
				if (FMath::Abs(FVector::DotProduct(Direction, Axes[Candidate])) > 1 - AxisTolerance)
				{
					AxisIndex = Candidate;
				}
			}
			if (AxisIndex == INDEX_NONE)
			{
				return FString::Printf(TEXT("the axis of joint \"%s\" is neither parallel nor perpendicular to the body's other joint axes"), *Name);
			}
			const EMjcfJointAxis Axis = bHinge ? HingeAxes[AxisIndex] : SlideAxes[AxisIndex];
			if (Constraint.Joints.ContainsByPredicate([Axis](const FMjcfImportedJoint& Other) { return Other.Axis == Axis; }))
			{
				return FString::Printf(TEXT("joint \"%s\" has the same axis as another %s of the body"), *Name, bHinge ? TEXT("hinge") : TEXT("slide"));
			}
			if (bHinge && !Source.Position.Equals(First.Position, PositionTolerance))
			{
				return FString::Printf(TEXT("hinge \"%s\" isn't at the same position as the body's other hinges"), *Name);
			}
			if (!bHinge && bHasHinge && AxisIndex != 0)
			{
				OutWarnings.Add(FString::Printf(TEXT("Slide \"%s\" comes after a hinge, so in MuJoCo its direction turns with the hinge; in Unreal it stays fixed to the parent body"), *Name));
			}
			bHasHinge |= bHinge;

			FMjcfImportedJoint& Joint = Constraint.Joints.Add_GetRef(MakeJoint(Source, Name));
			Joint.Axis = Axis;
			Joint.Direction = FVector::DotProduct(Direction, Axes[AxisIndex]) > 0 ? 1 : -1;

			// Unreal's limits reach equally far both ways from the pose where the constraint is at rest, so that pose goes in
			// the middle of the range. The component moves the constraint there when play begins.
			const double HalfRange = (Source.Range.Y - Source.Range.X) / 2;
			bool bLimited = Source.bLimited;
			if (bHinge)
			{
				const double Limit = FMath::RadiansToDegrees(HalfRange);
				if (bLimited && Limit >= MaxAngularLimit)
				{
					OutWarnings.Add(FString::Printf(TEXT("Hinge \"%s\" has no limits in Unreal, because its range is a full turn or more, which Unreal's limits can't express"), *Name));
					bLimited = false;
				}
				SetAngularLimit(Constraint, Axis, bLimited, bLimited ? Limit : 0);
			}
			else
			{
				const double Limit = HalfRange * FMjcfConversion::CentimetersPerMeter;
				if (bLimited && LinearLimit > 0 && !FMath::IsNearlyEqual(Limit, LinearLimit, 1e-3))
				{
					OutWarnings.Add(FString::Printf(TEXT("The slides of body \"%s\" all get the widest of their ranges, because Unreal has one limit for every direction a constraint slides in"), *BodyLabel));
				}
				LinearLimit = bLimited ? FMath::Max(LinearLimit, Limit) : LinearLimit;
				SetLinearMotion(Constraint, Axis, bLimited);
			}
			if (bLimited)
			{
				Joint.Reference = (Source.Range.X + Source.Range.Y) / 2;
			}
		}
		Constraint.ConstraintInstance.ProfileInstance.LinearLimit.Limit = float(LinearLimit);
		return FString();
	}
} // namespace

FString MjcfJointBuilder::SetUp(const FMjcfBody& Body, const FString& BodyLabel, UMjcfJointComponent& Constraint, FTransform& OutPlacement, TArray<FString>& OutWarnings)
{
	OutPlacement = FTransform::Identity;
	Constraint.Joints.Reset();
	LockEverything(Constraint);

	const bool bBall = Body.Joints.ContainsByPredicate([](const FMjcfJoint& Joint) { return Joint.Type == EMjcfJointType::Ball; });
	const FString Error = bBall ? SetUpBall(Body, BodyLabel, Constraint, OutPlacement) : SetUpHingesAndSlides(Body, BodyLabel, Constraint, OutPlacement, OutWarnings);
	if (!Error.IsEmpty())
	{
		OutPlacement = FTransform::Identity;
		Constraint.Joints.Reset();
		LockEverything(Constraint);
	}
	return Error;
}
