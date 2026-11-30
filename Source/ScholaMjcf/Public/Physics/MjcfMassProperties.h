// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"

/**
 * A rigid body's mass, center of mass, and inertia, all in the same frame and in MuJoCo's units and axes.
 *
 * MuJoCo computes a body's mass from its geoms when the body has no <inertial>, and bodies without joints move as one with
 * their parent, so the importer has to compute the mass of each shape, move it between frames, and add several together.
 */
struct SCHOLAMJCF_API FMjcfMassProperties
{
	/** Kilograms. */
	double Mass = 0;

	FVector CenterOfMass = FVector::ZeroVector;

	/** The symmetric inertia matrix about CenterOfMass along the frame's axes, in kg·m². */
	double Inertia[3][3] = {};

	// Solid shapes of uniform density, in kg/m³, centered on the origin and sized like MuJoCo's geoms. Cylinders and capsules
	// lie along Z, and a capsule's half-length doesn't include its round ends.
	static FMjcfMassProperties Sphere(double Radius, double Density);
	static FMjcfMassProperties Box(const FVector& HalfSize, double Density);
	static FMjcfMassProperties Cylinder(double Radius, double HalfLength, double Density);
	static FMjcfMassProperties Capsule(double Radius, double HalfLength, double Density);
	static FMjcfMassProperties Ellipsoid(const FVector& Radii, double Density);

	/**
	 * The solid enclosed by a closed triangle mesh, whichever way its triangles are wound. Indices holds three entries per
	 * triangle. The mass is zero when the mesh encloses no volume, for example when it is a flat sheet.
	 */
	static FMjcfMassProperties Mesh(TConstArrayView<FVector> Vertices, TConstArrayView<int32> Indices, double Density);

	/** A mass written as <inertial>: Moments are the inertia about the axes of Rotation. */
	static FMjcfMassProperties FromPrincipal(double Mass, const FVector& CenterOfMass, const FQuat& Rotation, const FVector& Moments);

	/** Returns the same body with mass NewMass instead, keeping its shape. */
	FMjcfMassProperties WithMass(double NewMass) const;

	/** Returns the same body expressed in the frame that Transform, a rotation and translation, takes this frame to. */
	FMjcfMassProperties Transformed(const FTransform& Transform) const;

	/** Joins Other, which must be in the same frame, to this body. */
	FMjcfMassProperties& operator+=(const FMjcfMassProperties& Other);

	/** Returns the inertia about the line through Point along Axis, which is what resists a hinge there. */
	double InertiaAbout(const FVector& Point, const FVector& Axis) const;

	/** Returns the inertia about the principal axes, and the rotation whose axes they are, as <inertial> writes them. */
	void GetPrincipal(FVector& OutMoments, FQuat& OutRotation) const;
};
