// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Physics/MjcfMassProperties.h"
#include "MjcfMath.h"

namespace
{
	/** Returns a body of mass Mass at the origin whose inertia about X, Y, and Z is Moments. */
	FMjcfMassProperties Diagonal(double Mass, const FVector& Moments)
	{
		FMjcfMassProperties Result;
		Result.Mass = Mass;
		for (int32 Axis = 0; Axis < 3; ++Axis)
		{
			Result.Inertia[Axis][Axis] = Moments[Axis];
		}
		return Result;
	}

	/** Adds Scale * A * B^T to Matrix. */
	void AddOuterProduct(double (&Matrix)[3][3], const FVector& A, const FVector& B, double Scale)
	{
		for (int32 Row = 0; Row < 3; ++Row)
		{
			for (int32 Column = 0; Column < 3; ++Column)
			{
				Matrix[Row][Column] += Scale * A[Row] * B[Column];
			}
		}
	}

	/**
	 * Adds the inertia of a point of mass Mass at Offset from the axes' origin, which is the parallel axis theorem:
	 * I += m (|d|² E - d dᵀ), where d is Offset and E is the identity matrix.
	 */
	void AddPointInertia(double (&Inertia)[3][3], double Mass, const FVector& Offset)
	{
		for (int32 Axis = 0; Axis < 3; ++Axis)
		{
			Inertia[Axis][Axis] += Mass * Offset.SizeSquared();
		}
		AddOuterProduct(Inertia, Offset, Offset, -Mass);
	}
} // namespace

// m = ρ 4/3 π r³
// Ixx = Iyy = Izz = 2/5 m r²
FMjcfMassProperties FMjcfMassProperties::Sphere(double Radius, double Density)
{
	const double Mass = Density * 4.0 / 3.0 * UE_DOUBLE_PI * Radius * Radius * Radius;
	return Diagonal(Mass, FVector(0.4 * Mass * Radius * Radius));
}

// With half-sizes a, b, c:
// m = ρ 8abc
// Ixx = m/3 (b² + c²), Iyy = m/3 (a² + c²), Izz = m/3 (a² + b²)
FMjcfMassProperties FMjcfMassProperties::Box(const FVector& HalfSize, double Density)
{
	const double Mass = Density * 8 * HalfSize.X * HalfSize.Y * HalfSize.Z;
	const FVector Squared = HalfSize * HalfSize;
	return Diagonal(Mass, Mass / 3 * FVector(Squared.Y + Squared.Z, Squared.X + Squared.Z, Squared.X + Squared.Y));
}

// With half-length h:
// m = ρ π r² 2h
// Ixx = Iyy = m (r²/4 + h²/3), Izz = m r²/2
FMjcfMassProperties FMjcfMassProperties::Cylinder(double Radius, double HalfLength, double Density)
{
	const double Mass = Density * UE_DOUBLE_PI * Radius * Radius * 2 * HalfLength;
	const double Sideways = Mass * (Radius * Radius / 4 + HalfLength * HalfLength / 3);
	return Diagonal(Mass, FVector(Sideways, Sideways, Mass * Radius * Radius / 2));
}

// With half-length h, the cylinder as above plus two half spheres of total mass ms = ρ 4/3 π r³:
// Ixx = Iyy = cylinder + ms (2/5 r² + h² + 3/4 r h), Izz = cylinder + 2/5 ms r²
FMjcfMassProperties FMjcfMassProperties::Capsule(double Radius, double HalfLength, double Density)
{
	// A cylinder with half of a sphere on each end. Each half sphere's center of mass is 3/8 of a radius beyond the cylinder.
	FMjcfMassProperties Result = Cylinder(Radius, HalfLength, Density);
	const FMjcfMassProperties Ends = Sphere(Radius, Density);
	const double Sideways = Ends.Mass * (0.4 * Radius * Radius + HalfLength * HalfLength + 0.75 * Radius * HalfLength);
	Result.Mass += Ends.Mass;
	Result.Inertia[0][0] += Sideways;
	Result.Inertia[1][1] += Sideways;
	Result.Inertia[2][2] += Ends.Inertia[2][2];
	return Result;
}

// With radii a, b, c:
// m = ρ 4/3 π abc
// Ixx = m/5 (b² + c²), Iyy = m/5 (a² + c²), Izz = m/5 (a² + b²)
FMjcfMassProperties FMjcfMassProperties::Ellipsoid(const FVector& Radii, double Density)
{
	const double Mass = Density * 4.0 / 3.0 * UE_DOUBLE_PI * Radii.X * Radii.Y * Radii.Z;
	const FVector Squared = Radii * Radii;
	return Diagonal(Mass, Mass / 5 * FVector(Squared.Y + Squared.Z, Squared.X + Squared.Z, Squared.X + Squared.Y));
}

// For each triangle A, B, C, with the origin as the tetrahedron's fourth corner:
// V = A · (B × C) / 6
// ∫ P dV = V/4 (A + B + C)
// S = ∫ P Pᵀ dV = V/20 (A Aᵀ + B Bᵀ + C Cᵀ + (A + B + C)(A + B + C)ᵀ)
// Summed over the triangles: m = ρ V, c = ∫ P dV / V, I about the origin = ρ (tr(S) E - S), I about c = that - m (|c|² E - c cᵀ)
FMjcfMassProperties FMjcfMassProperties::Mesh(TConstArrayView<FVector> Vertices, TConstArrayView<int32> Indices, double Density)
{
	// Each triangle and the origin make a tetrahedron whose volume is negative when the triangle faces the origin, so the
	// tetrahedra of a closed mesh add up to the solid it encloses. SecondMoment is the integral of P * P^T over that solid.
	double Volume = 0;
	FVector FirstMoment = FVector::ZeroVector;
	double SecondMoment[3][3] = {};
	for (int32 Corner = 0; Corner + 2 < Indices.Num(); Corner += 3)
	{
		const FVector& A = Vertices[Indices[Corner]];
		const FVector& B = Vertices[Indices[Corner + 1]];
		const FVector& C = Vertices[Indices[Corner + 2]];
		const double TetrahedronVolume = FVector::DotProduct(A, FVector::CrossProduct(B, C)) / 6;
		const FVector Sum = A + B + C;
		Volume += TetrahedronVolume;
		FirstMoment += TetrahedronVolume / 4 * Sum;
		AddOuterProduct(SecondMoment, A, A, TetrahedronVolume / 20);
		AddOuterProduct(SecondMoment, B, B, TetrahedronVolume / 20);
		AddOuterProduct(SecondMoment, C, C, TetrahedronVolume / 20);
		AddOuterProduct(SecondMoment, Sum, Sum, TetrahedronVolume / 20);
	}

	FMjcfMassProperties Result;
	if (FMath::IsNearlyZero(Volume, 1e-18))
	{
		return Result;
	}
	// Triangles wound the other way give the same solid with every sum negated.
	const double Scale = Density * (Volume < 0 ? -1 : 1);
	Result.Mass = Scale * Volume;
	Result.CenterOfMass = FirstMoment / Volume;
	const double Trace = SecondMoment[0][0] + SecondMoment[1][1] + SecondMoment[2][2];
	for (int32 Row = 0; Row < 3; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			Result.Inertia[Row][Column] = Scale * ((Row == Column ? Trace : 0) - SecondMoment[Row][Column]);
		}
	}
	// That is the inertia about the origin; move it to the center of mass.
	AddPointInertia(Result.Inertia, -Result.Mass, Result.CenterOfMass);
	return Result;
}

// I = R diag(Moments) Rᵀ
FMjcfMassProperties FMjcfMassProperties::FromPrincipal(double Mass, const FVector& CenterOfMass, const FQuat& Rotation, const FVector& Moments)
{
	FMjcfMassProperties Result = Diagonal(Mass, Moments).Transformed(FTransform(Rotation));
	Result.CenterOfMass = CenterOfMass;
	return Result;
}

// I' = I m' / m
FMjcfMassProperties FMjcfMassProperties::WithMass(double NewMass) const
{
	FMjcfMassProperties Result = *this;
	const double Scale = Mass > 0 ? NewMass / Mass : 0;
	Result.Mass = NewMass;
	for (double (&Row)[3] : Result.Inertia)
	{
		for (double& Value : Row)
		{
			Value *= Scale;
		}
	}
	return Result;
}

// c' = R c + t
// I' = R I Rᵀ
FMjcfMassProperties FMjcfMassProperties::Transformed(const FTransform& Transform) const
{
	FMjcfMassProperties Result;
	Result.Mass = Mass;
	Result.CenterOfMass = Transform.TransformPositionNoScale(CenterOfMass);
	// R * Inertia * R^T, where the columns of R are the old axes seen from the new frame.
	const FVector Axes[3] = { Transform.GetUnitAxis(EAxis::X), Transform.GetUnitAxis(EAxis::Y), Transform.GetUnitAxis(EAxis::Z) };
	for (int32 Row = 0; Row < 3; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			AddOuterProduct(Result.Inertia, Axes[Row], Axes[Column], Inertia[Row][Column]);
		}
	}
	return Result;
}

// m = m1 + m2
// c = (m1 c1 + m2 c2) / m
// I = I1 + m1 (|d1|² E - d1 d1ᵀ) + I2 + m2 (|d2|² E - d2 d2ᵀ), where di = ci - c
FMjcfMassProperties& FMjcfMassProperties::operator+=(const FMjcfMassProperties& Other)
{
	const double Total = Mass + Other.Mass;
	if (Total <= 0)
	{
		return *this;
	}
	const FVector NewCenter = (Mass * CenterOfMass + Other.Mass * Other.CenterOfMass) / Total;
	AddPointInertia(Inertia, Mass, CenterOfMass - NewCenter);
	for (int32 Row = 0; Row < 3; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			Inertia[Row][Column] += Other.Inertia[Row][Column];
		}
	}
	AddPointInertia(Inertia, Other.Mass, Other.CenterOfMass - NewCenter);
	Mass = Total;
	CenterOfMass = NewCenter;
	return *this;
}

// With u the unit axis and p the point: uᵀ I u + m |(c - p) × u|²
double FMjcfMassProperties::InertiaAbout(const FVector& Point, const FVector& Axis) const
{
	const FVector Unit = Axis.GetSafeNormal();
	double AboutCenter = 0;
	for (int32 Row = 0; Row < 3; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			AboutCenter += Unit[Row] * Inertia[Row][Column] * Unit[Column];
		}
	}
	return AboutCenter + Mass * FVector::CrossProduct(CenterOfMass - Point, Unit).SizeSquared();
}

// I = R diag(Moments) Rᵀ, solved for R and Moments
void FMjcfMassProperties::GetPrincipal(FVector& OutMoments, FQuat& OutRotation) const
{
	FMjcfMath::DiagonalizeInertia(Inertia, OutMoments, OutRotation);
}
