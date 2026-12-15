// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"

/**
 * Pure helpers for converting between a joint's constraint space and the body space that a PhysicsControl
 * drive target lives in.
 *
 * A physics asset constraint defines twist and swing in its own reference frames: Frame1 is attached to the
 * child body and Frame2 to the parent body, each given as a rotation relative to its body. A PhysicsControl
 * drive, on the other hand, targets the rotation of the child body relative to the parent body, with identity
 * frames. These two spaces only agree when the constraint frames are aligned with the bones.
 *
 * Conventions (matching UE's constraint conventions and the agent component's action mapping):
 *   Twist  is about the constraint X axis (FRotator Roll)
 *   Swing1 is about the constraint Z axis (FRotator Yaw)
 *   Swing2 is about the constraint Y axis (FRotator Pitch)
 */
namespace ScholaPhysicsControl::JointFrames
{
	/** Joint angles in the constraint frame, in degrees. */
	struct FJointAngles
	{
		double Twist = 0.0;
		double Swing1 = 0.0;
		double Swing2 = 0.0;
	};

	/**
	 * Converts a rotation of Frame1 relative to Frame2 (constraint space) into the rotation of the child body
	 * relative to the parent body (the space a PhysicsControl drive target is expressed in).
	 *
	 * @param ChildFrame Constraint Frame1 rotation, relative to the child body.
	 * @param ParentFrame Constraint Frame2 rotation, relative to the parent body.
	 * @param ConstraintRotation Rotation of Frame1 relative to Frame2.
	 */
	inline FQuat ConstraintToBodyRotation(const FQuat& ChildFrame, const FQuat& ParentFrame, const FQuat& ConstraintRotation)
	{
		return (ParentFrame * ConstraintRotation * ChildFrame.Inverse()).GetNormalized();
	}

	/** Inverse of ConstraintToBodyRotation: the child body's rotation relative to the parent body, expressed in constraint space. */
	inline FQuat BodyToConstraintRotation(const FQuat& ChildFrame, const FQuat& ParentFrame, const FQuat& BodyRotation)
	{
		return (ParentFrame.Inverse() * BodyRotation * ChildFrame).GetNormalized();
	}

	/**
	 * Converts a constraint-space offset into the target a control expects when it also uses skeletal animation.
	 *
	 * Such a control drives the child body towards Animation * Target (bone space, child relative to parent), so
	 * the offset acts on the child side. For the result to equal the animated constraint rotation followed by
	 * Offset, the target must be the offset expressed in the child body's axes: ChildFrame * Offset * ChildFrame^-1.
	 *
	 * @param ChildFrame Constraint Frame1 rotation, relative to the child body.
	 * @param ConstraintOffset Rotation applied after the animated constraint rotation, in constraint space.
	 */
	inline FQuat AnimationOffsetToBodyRotation(const FQuat& ChildFrame, const FQuat& ConstraintOffset)
	{
		return (ChildFrame * ConstraintOffset * ChildFrame.Inverse()).GetNormalized();
	}

	/** Inverse of AnimationOffsetToBodyRotation: the constraint-space offset held by an animation-relative target. */
	inline FQuat BodyRotationToAnimationOffset(const FQuat& ChildFrame, const FQuat& BodyTarget)
	{
		return (ChildFrame.Inverse() * BodyTarget * ChildFrame).GetNormalized();
	}

	/** Builds a constraint-space rotation from (Twist, Swing1, Swing2) angles in degrees. */
	inline FQuat MakeConstraintRotation(double TwistDegrees, double Swing1Degrees, double Swing2Degrees)
	{
		return FRotator(Swing2Degrees, Swing1Degrees, TwistDegrees).Quaternion();
	}

	/** Reads (Twist, Swing1, Swing2) in degrees from a constraint-space rotation. */
	inline FJointAngles GetConstraintAngles(const FQuat& ConstraintRotation)
	{
		const FRotator Rotator = ConstraintRotation.Rotator();
		FJointAngles Angles;
		Angles.Twist = Rotator.Roll;
		Angles.Swing1 = Rotator.Yaw;
		Angles.Swing2 = Rotator.Pitch;
		return Angles;
	}

	/**
	 * Converts an angular velocity (rad/s) of Frame1 relative to Frame2, expressed in the constraint (Frame2) axes,
	 * into the rates of change of (Twist, Swing1, Swing2) in rad/s.
	 *
	 * The angles come from FRotator, where a positive Roll or Pitch is a rotation about -X or -Y in quaternion
	 * terms, while a positive Yaw is a rotation about +Z. The X and Y components are therefore negated so the
	 * rates match the sign of the angles. This is exact for motion about a single axis.
	 */
	inline FVector ToJointRates(const FVector& AngularVelocity)
	{
		return FVector(-AngularVelocity.X, AngularVelocity.Z, -AngularVelocity.Y);
	}

	/**
	 * Measures a joint's angles in constraint space from the world rotations of its two bodies.
	 *
	 * @param ParentWorld World rotation of the parent body.
	 * @param ChildWorld World rotation of the child body.
	 * @param ChildFrame Constraint Frame1 rotation, relative to the child body.
	 * @param ParentFrame Constraint Frame2 rotation, relative to the parent body.
	 */
	inline FJointAngles MeasureJointAngles(const FQuat& ParentWorld, const FQuat& ChildWorld, const FQuat& ChildFrame, const FQuat& ParentFrame)
	{
		const FQuat BodyRotation = ParentWorld.Inverse() * ChildWorld;
		return GetConstraintAngles(BodyToConstraintRotation(ChildFrame, ParentFrame, BodyRotation));
	}
}
