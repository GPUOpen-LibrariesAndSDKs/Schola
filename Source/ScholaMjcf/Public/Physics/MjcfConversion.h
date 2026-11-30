// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"

/**
 * @brief Converts MuJoCo positions, rotations, and mesh vertices to Unreal's.
 *
 * MuJoCo uses meters and right-handed axes, and Unreal uses centimeters and left-handed axes. Both are Z-up, so X and Z are
 * kept and Y is mirrored, which is also how Unreal imports OBJ files.
 *
 * Placing converted geometry with a converted position and rotation gives the same result as converting geometry that was
 * placed in MuJoCo, so meshes and the transforms that place them can be converted separately.
 */
class SCHOLAMJCF_API FMjcfConversion
{
public:
	static constexpr double CentimetersPerMeter = 100.0;

	static FVector ConvertPosition(const FVector& Position);

	/**
	 * @param Rotation A rotation of MuJoCo coordinates. MJCF writes quaternions as "w x y z", while FQuat takes (X, Y, Z, W).
	 */
	static FQuat ConvertRotation(const FQuat& Rotation);

	/** Returns the matrix that takes a mesh file's vertices to Unreal, applying the MJCF mesh scale first. */
	static FMatrix MeshToUnreal(const FVector& MeshScale);

	/** Converts a direction, such as a joint axis, which is mirrored like a position but keeps its length. */
	static FVector ConvertDirection(const FVector& Direction);

	// Unreal measures length in centimeters and keeps kilograms and seconds, so its unit of force is kg·cm/s² (a hundredth of
	// a newton) and its unit of torque is kg·cm²/s². Mass needs no conversion.

	/** Newtons to kg·cm/s². */
	static constexpr double ConvertForce(double Newtons) { return Newtons * CentimetersPerMeter; }

	/** Newton meters to kg·cm²/s². Also converts angular stiffness (N·m/rad) and angular damping (N·m·s/rad). */
	static constexpr double ConvertTorque(double NewtonMeters) { return NewtonMeters * CentimetersPerMeter * CentimetersPerMeter; }

	/** kg·m² to kg·cm². */
	static constexpr double ConvertInertia(double KilogramSquareMeters) { return KilogramSquareMeters * CentimetersPerMeter * CentimetersPerMeter; }
};
