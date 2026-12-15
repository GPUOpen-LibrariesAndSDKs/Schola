// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Misc/AutomationTest.h"

#include "PhysicsControlJointFrames.h"

#if WITH_DEV_AUTOMATION_TESTS

using namespace ScholaPhysicsControl::JointFrames;

namespace
{
	constexpr double AngleToleranceDegrees = 1e-3;
	constexpr double AxisTolerance = 1e-4;

	// Constraint frame rotated 90 degrees about the bone Z axis: the constraint X axis (twist) lies along the bone Y axis.
	FQuat MakeRotatedFrame()
	{
		return FRotator(0.0, 90.0, 0.0).Quaternion();
	}

	// An arbitrary, different frame for the parent side, so Frame1 != Frame2.
	FQuat MakeOtherFrame()
	{
		return FRotator(20.0, -35.0, 50.0).Quaternion();
	}

	bool NearlyEqual(double A, double B, double Tolerance)
	{
		return FMath::Abs(A - B) <= Tolerance;
	}

	double ShortestAngleDegrees(const FQuat& Q)
	{
		return FMath::RadiansToDegrees(Q.AngularDistance(FQuat::Identity));
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_IdentityFrames_PassThrough_Test,
	"Schola.PhysicsControl.JointFrames.IdentityFrames.PassThrough",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_IdentityFrames_PassThrough_Test::RunTest(const FString& Parameters)
{
	const FQuat Constraint = MakeConstraintRotation(10.0, 20.0, 30.0);
	const FQuat Body = ConstraintToBodyRotation(FQuat::Identity, FQuat::Identity, Constraint);

	TestTrue(TEXT("With identity frames the body rotation equals the constraint rotation"),
		Body.AngularDistance(Constraint) < 1e-6);

	const FJointAngles Angles = GetConstraintAngles(BodyToConstraintRotation(FQuat::Identity, FQuat::Identity, Body));
	TestTrue(TEXT("Twist round trips"), NearlyEqual(Angles.Twist, 10.0, AngleToleranceDegrees));
	TestTrue(TEXT("Swing1 round trips"), NearlyEqual(Angles.Swing1, 20.0, AngleToleranceDegrees));
	TestTrue(TEXT("Swing2 round trips"), NearlyEqual(Angles.Swing2, 30.0, AngleToleranceDegrees));

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_RotatedHinge_CommandDrivesBoneAxis_Test,
	"Schola.PhysicsControl.JointFrames.RotatedHinge.CommandDrivesBoneAxis",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_RotatedHinge_CommandDrivesBoneAxis_Test::RunTest(const FString& Parameters)
{
	// A hinge whose only unlocked axis is the constraint X axis (twist), with both frames rotated so that
	// the constraint X axis is the bone Y axis.
	const FQuat Frame = MakeRotatedFrame();
	const FQuat Command = MakeConstraintRotation(30.0, 0.0, 0.0);
	const FQuat Body = ConstraintToBodyRotation(Frame, Frame, Command);

	TestTrue(TEXT("The drive target has the commanded magnitude"),
		NearlyEqual(ShortestAngleDegrees(Body), 30.0, AngleToleranceDegrees));

	const FVector Axis = Body.GetRotationAxis();
	TestTrue(TEXT("The drive target rotates about the bone Y axis"),
		NearlyEqual(FMath::Abs(Axis | FVector::YAxisVector), 1.0, AxisTolerance));
	TestTrue(TEXT("The drive target has no component about the bone X axis"),
		NearlyEqual(Axis | FVector::XAxisVector, 0.0, AxisTolerance));
	TestTrue(TEXT("The drive target has no component about the bone Z axis"),
		NearlyEqual(Axis | FVector::ZAxisVector, 0.0, AxisTolerance));

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_RotatedHinge_RoundTripAllAxes_Test,
	"Schola.PhysicsControl.JointFrames.RotatedHinge.RoundTripAllAxes",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_RotatedHinge_RoundTripAllAxes_Test::RunTest(const FString& Parameters)
{
	const FQuat ChildFrame = MakeRotatedFrame();
	const FQuat ParentFrame = MakeOtherFrame();

	struct FCase
	{
		const TCHAR* Name;
		double Twist;
		double Swing1;
		double Swing2;
	};
	const FCase Cases[] = {
		{ TEXT("Twist only"), 25.0, 0.0, 0.0 },
		{ TEXT("Swing1 only"), 0.0, -30.0, 0.0 },
		{ TEXT("Swing2 only"), 0.0, 0.0, 40.0 },
		{ TEXT("Negative twist"), -45.0, 0.0, 0.0 },
	};

	for (const FCase& Case : Cases)
	{
		const FQuat Command = MakeConstraintRotation(Case.Twist, Case.Swing1, Case.Swing2);
		const FQuat Body = ConstraintToBodyRotation(ChildFrame, ParentFrame, Command);
		const FJointAngles Angles = GetConstraintAngles(BodyToConstraintRotation(ChildFrame, ParentFrame, Body));

		TestTrue(FString::Printf(TEXT("%s: twist round trips"), Case.Name), NearlyEqual(Angles.Twist, Case.Twist, AngleToleranceDegrees));
		TestTrue(FString::Printf(TEXT("%s: swing1 round trips"), Case.Name), NearlyEqual(Angles.Swing1, Case.Swing1, AngleToleranceDegrees));
		TestTrue(FString::Printf(TEXT("%s: swing2 round trips"), Case.Name), NearlyEqual(Angles.Swing2, Case.Swing2, AngleToleranceDegrees));
	}

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_RotatedHinge_MeasureMatchesCommand_Test,
	"Schola.PhysicsControl.JointFrames.RotatedHinge.MeasureMatchesCommand",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_RotatedHinge_MeasureMatchesCommand_Test::RunTest(const FString& Parameters)
{
	// The parent body has an arbitrary world orientation. The child is placed by applying the drive target
	// derived from a twist-only command, then the joint is measured back from the two world rotations.
	const FQuat Frame = MakeRotatedFrame();
	const FQuat ParentWorld = FRotator(15.0, 70.0, -10.0).Quaternion();

	const FQuat Command = MakeConstraintRotation(30.0, 0.0, 0.0);
	const FQuat BodyRotation = ConstraintToBodyRotation(Frame, Frame, Command);
	const FQuat ChildWorld = ParentWorld * BodyRotation;

	const FJointAngles Measured = MeasureJointAngles(ParentWorld, ChildWorld, Frame, Frame);

	TestTrue(TEXT("Measured twist equals the command"), NearlyEqual(Measured.Twist, 30.0, AngleToleranceDegrees));
	TestTrue(TEXT("Locked swing1 stays at zero"), NearlyEqual(Measured.Swing1, 0.0, AngleToleranceDegrees));
	TestTrue(TEXT("Locked swing2 stays at zero"), NearlyEqual(Measured.Swing2, 0.0, AngleToleranceDegrees));

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_JointRates_MatchAngleDerivative_Test,
	"Schola.PhysicsControl.JointFrames.JointRates.MatchAngleDerivative",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_JointRates_MatchAngleDerivative_Test::RunTest(const FString& Parameters)
{
	// A small change in one joint angle gives a relative rotation. Its rotation vector is the angular velocity
	// over a unit time step, expressed in the constraint axes. ToJointRates must turn that back into a rate
	// with the same sign as the angle change.
	constexpr double DeltaDegrees = 0.1;
	const double ExpectedRate = FMath::DegreesToRadians(DeltaDegrees);

	struct FCase
	{
		const TCHAR* Name;
		int32 Axis; // 0 = twist, 1 = swing1, 2 = swing2
	};
	const FCase Cases[] = {
		{ TEXT("Twist"), 0 },
		{ TEXT("Swing1"), 1 },
		{ TEXT("Swing2"), 2 },
	};

	for (const FCase& Case : Cases)
	{
		// Start from the rest pose so the motion is about a single axis.
		double Before[3] = { 0.0, 0.0, 0.0 };
		double After[3] = { 0.0, 0.0, 0.0 };
		After[Case.Axis] += DeltaDegrees;

		const FQuat Q1 = MakeConstraintRotation(Before[0], Before[1], Before[2]);
		const FQuat Q2 = MakeConstraintRotation(After[0], After[1], After[2]);
		const FVector Rates = ToJointRates((Q2 * Q1.Inverse()).ToRotationVector());

		const double Measured = Case.Axis == 0 ? Rates.X : (Case.Axis == 1 ? Rates.Y : Rates.Z);
		TestTrue(FString::Printf(TEXT("%s: rate has the sign and size of the angle change"), Case.Name),
			NearlyEqual(Measured, ExpectedRate, ExpectedRate * 0.05));
	}

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_RotatedHinge_BoneFrameAnglesMisattributeAxis_Test,
	"Schola.PhysicsControl.JointFrames.RotatedHinge.BoneFrameAnglesMisattributeAxis",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_RotatedHinge_BoneFrameAnglesMisattributeAxis_Test::RunTest(const FString& Parameters)
{
	// Documents why bone-frame angles cannot be used with constraint lock flags. For a hinge whose twist axis
	// is the bone Y axis, reading the relative rotation as bone-frame Euler angles reports the motion as
	// Pitch, and reports no Roll, even though the unlocked constraint axis is twist (Roll).
	const FQuat Frame = MakeRotatedFrame();
	const FQuat Command = MakeConstraintRotation(30.0, 0.0, 0.0);
	const FQuat BodyRotation = ConstraintToBodyRotation(Frame, Frame, Command);

	const FRotator BoneFrameEuler = BodyRotation.Rotator();
	TestTrue(TEXT("Bone-frame roll is zero"), NearlyEqual(BoneFrameEuler.Roll, 0.0, AngleToleranceDegrees));
	TestTrue(TEXT("Bone-frame yaw is zero"), NearlyEqual(BoneFrameEuler.Yaw, 0.0, AngleToleranceDegrees));
	TestTrue(TEXT("Bone-frame pitch carries the motion"), NearlyEqual(FMath::Abs(BoneFrameEuler.Pitch), 30.0, AngleToleranceDegrees));

	const FJointAngles ConstraintAngles = GetConstraintAngles(BodyToConstraintRotation(Frame, Frame, BodyRotation));
	TestTrue(TEXT("Constraint-frame twist carries the motion"), NearlyEqual(ConstraintAngles.Twist, 30.0, AngleToleranceDegrees));

	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FJointFrames_AnimationOffset_AppliesAboutConstraintAxes_Test,
	"Schola.PhysicsControl.JointFrames.AnimationOffset.AppliesAboutConstraintAxes",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FJointFrames_AnimationOffset_AppliesAboutConstraintAxes_Test::RunTest(const FString& Parameters)
{
	// An animation-relative control drives the child towards Animation * Target. Applying the offset target on top
	// of an animated pose must give the animated constraint rotation followed by the offset, in constraint space.
	const FQuat ChildFrame = MakeRotatedFrame();
	const FQuat ParentFrame = MakeOtherFrame();
	const FQuat AnimatedConstraint = MakeConstraintRotation(10.0, 0.0, 0.0);
	const FQuat Offset = MakeConstraintRotation(20.0, 0.0, 0.0);

	const FQuat AnimatedBody = ConstraintToBodyRotation(ChildFrame, ParentFrame, AnimatedConstraint);
	const FQuat Target = AnimationOffsetToBodyRotation(ChildFrame, Offset);
	const FJointAngles Result = GetConstraintAngles(BodyToConstraintRotation(ChildFrame, ParentFrame, AnimatedBody * Target));

	TestTrue(TEXT("Twist offsets add about the constraint twist axis"), NearlyEqual(Result.Twist, 30.0, AngleToleranceDegrees));
	TestTrue(TEXT("Swing1 stays at zero"), NearlyEqual(Result.Swing1, 0.0, AngleToleranceDegrees));
	TestTrue(TEXT("Swing2 stays at zero"), NearlyEqual(Result.Swing2, 0.0, AngleToleranceDegrees));

	const FJointAngles RoundTrip = GetConstraintAngles(BodyRotationToAnimationOffset(ChildFrame, Target));
	TestTrue(TEXT("The offset round trips"), NearlyEqual(RoundTrip.Twist, 20.0, AngleToleranceDegrees));

	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
