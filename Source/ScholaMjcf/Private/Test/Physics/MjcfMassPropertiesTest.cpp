// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Misc/AutomationTest.h"
#include "Physics/MjcfMassProperties.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace MjcfMassPropertiesTest
{
	/** The corners of a box from -HalfSize to HalfSize, and its twelve triangles, wound counterclockwise seen from outside. */
	void MakeBoxMesh(const FVector& HalfSize, TArray<FVector>& OutVertices, TArray<int32>& OutIndices)
	{
		for (int32 Corner = 0; Corner < 8; ++Corner)
		{
			OutVertices.Add(HalfSize * FVector(Corner & 1 ? 1 : -1, Corner & 2 ? 1 : -1, Corner & 4 ? 1 : -1));
		}
		OutIndices = {
			0, 2, 3, 0, 3, 1, // bottom
			4, 5, 7, 4, 7, 6, // top
			0, 1, 5, 0, 5, 4, // front
			2, 6, 7, 2, 7, 3, // back
			0, 4, 6, 0, 6, 2, // left
			1, 3, 7, 1, 7, 5, // right
		};
	}

	FVector Diagonal(const FMjcfMassProperties& Properties)
	{
		return FVector(Properties.Inertia[0][0], Properties.Inertia[1][1], Properties.Inertia[2][2]);
	}

	/** Returns the three moments from smallest to largest, since the order of principal axes is arbitrary. */
	FVector Sorted(const FVector& Moments)
	{
		TArray<double> Values = { Moments.X, Moments.Y, Moments.Z };
		Values.Sort();
		return FVector(Values[0], Values[1], Values[2]);
	}
} // namespace MjcfMassPropertiesTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfMassPropertiesShapesTest, "Schola.Mjcf.MassProperties.Shapes", EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)
bool FMjcfMassPropertiesShapesTest::RunTest(const FString& Parameters)
{
	using namespace MjcfMassPropertiesTest;

	// The expected values are what MuJoCo 3.3.1 computes for a geom of each shape at its default density of 1000 kg/m^3.
	const FMjcfMassProperties Box = FMjcfMassProperties::Box(FVector(0.1), 1000);
	TestEqual(TEXT("Box mass"), Box.Mass, 8.0, 1e-9);
	TestEqual(TEXT("Box inertia"), Diagonal(Box), FVector(0.053333333), 1e-8);

	const FMjcfMassProperties Sphere = FMjcfMassProperties::Sphere(0.05, 1000);
	TestEqual(TEXT("Sphere mass"), Sphere.Mass, 0.523598776, 1e-8);
	TestEqual(TEXT("Sphere inertia"), Diagonal(Sphere), FVector(0.000523599), 1e-8);

	const FMjcfMassProperties Capsule = FMjcfMassProperties::Capsule(0.05, 0.2, 1000);
	TestEqual(TEXT("Capsule mass"), Capsule.Mass, 3.665191429, 1e-8);
	TestEqual(TEXT("Capsule inertia"), Diagonal(Capsule), FVector(0.069245938, 0.069245938, 0.004450590), 1e-8);

	const FMjcfMassProperties Cylinder = FMjcfMassProperties::Cylinder(0.1, 0.02, 1000);
	TestEqual(TEXT("Cylinder mass"), Cylinder.Mass, 1.256637061, 1e-8);
	TestEqual(TEXT("Cylinder inertia"), Diagonal(Cylinder), FVector(0.003309144, 0.003309144, 0.006283185), 1e-8);

	const FMjcfMassProperties Ellipsoid = FMjcfMassProperties::Ellipsoid(FVector(0.05, 0.06, 0.07), 1000);
	TestEqual(TEXT("Ellipsoid mass"), Ellipsoid.Mass, 0.879645943, 1e-8);
	TestEqual(TEXT("Ellipsoid inertia"), Diagonal(Ellipsoid), FVector(0.001495398, 0.001301876, 0.001073168), 1e-8);

	TestEqual(TEXT("A mass attribute replaces the mass and scales the inertia"), Diagonal(Box.WithMass(4)), FVector(0.026666667), 1e-8);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfMassPropertiesMeshTest, "Schola.Mjcf.MassProperties.Mesh", EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)
bool FMjcfMassPropertiesMeshTest::RunTest(const FString& Parameters)
{
	using namespace MjcfMassPropertiesTest;

	// A mesh in the shape of a box weighs what the box does, wherever it is.
	const FVector HalfSize(0.05, 0.1, 0.15);
	const FVector Offset(0.3, -0.2, 0.7);
	const FMjcfMassProperties Expected = FMjcfMassProperties::Box(HalfSize, 500);
	TArray<FVector> Vertices;
	TArray<int32> Indices;
	MakeBoxMesh(HalfSize, Vertices, Indices);
	for (FVector& Vertex : Vertices)
	{
		Vertex += Offset;
	}

	const FMjcfMassProperties Mesh = FMjcfMassProperties::Mesh(Vertices, Indices, 500);
	TestEqual(TEXT("Mass"), Mesh.Mass, Expected.Mass, 1e-9);
	TestEqual(TEXT("Center of mass"), Mesh.CenterOfMass, Offset, 1e-9);
	TestEqual(TEXT("Inertia about the center of mass"), Diagonal(Mesh), Diagonal(Expected), 1e-9);
	TestEqual(TEXT("No products of inertia"), FVector(Mesh.Inertia[0][1], Mesh.Inertia[0][2], Mesh.Inertia[1][2]), FVector::ZeroVector, 1e-9);

	// Mirroring a mesh to Unreal's axes turns its triangles inside out, which must not matter.
	TArray<int32> Reversed = Indices;
	for (int32 Corner = 0; Corner < Reversed.Num(); Corner += 3)
	{
		Reversed.Swap(Corner, Corner + 1);
	}
	const FMjcfMassProperties InsideOut = FMjcfMassProperties::Mesh(Vertices, Reversed, 500);
	TestEqual(TEXT("Inside-out mass"), InsideOut.Mass, Expected.Mass, 1e-9);
	TestEqual(TEXT("Inside-out center of mass"), InsideOut.CenterOfMass, Offset, 1e-9);
	TestEqual(TEXT("Inside-out inertia"), Diagonal(InsideOut), Diagonal(Expected), 1e-9);

	const TArray<FVector> Sheet = { FVector(0, 0, 0), FVector(1, 0, 0), FVector(0, 1, 0) };
	TestEqual(TEXT("A flat mesh has no mass"), FMjcfMassProperties::Mesh(Sheet, TArray<int32>{ 0, 1, 2 }, 1000).Mass, 0.0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfMassPropertiesCombiningTest, "Schola.Mjcf.MassProperties.Combining", EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)
bool FMjcfMassPropertiesCombiningTest::RunTest(const FString& Parameters)
{
	using namespace MjcfMassPropertiesTest;

	// The "compound" body of Resources/Test/Mjcf/physics/bodies.xml and its jointless child, put together the way the
	// importer does. The expected values are what MuJoCo 3.3.1 reports for the two bodies as one.
	FMjcfMassProperties Compound = FMjcfMassProperties::Capsule(0.05, 0.2, 1000).Transformed(FTransform(FVector(0, 0, 0.1)));
	Compound += FMjcfMassProperties::Cylinder(0.1, 0.02, 1000).WithMass(2).Transformed(FTransform(FVector(0.3, 0, 0)));

	FMjcfMassProperties Welded = FMjcfMassProperties::Box(FVector(0.05, 0.1, 0.15), 500);
	Welded += FMjcfMassProperties::Ellipsoid(FVector(0.05, 0.06, 0.07), 1000).Transformed(FTransform(FVector(0, 0, 0.3)));
	TestEqual(TEXT("Child mass"), Welded.Mass, 3.879645943, 1e-8);
	TestEqual(TEXT("Child center of mass"), Welded.CenterOfMass, FVector(0, 0, 0.068020069), 1e-8);

	const FTransform WeldedInCompound(FQuat(FVector::XAxisVector, 0.785398), FVector(0, 0.2, 0));
	Compound += Welded.Transformed(WeldedInCompound);
	TestEqual(TEXT("Total mass"), Compound.Mass, 9.544837372, 1e-8);
	TestEqual(TEXT("Total center of mass"), Compound.CenterOfMass, FVector(0.062861207, 0.06174313, 0.057949678), 1e-7);
	TestEqual(TEXT("Inertia about X"), Compound.Inertia[0][0], 0.236433364, 1e-7);
	TestEqual(TEXT("Product of inertia of X and Y"), Compound.Inertia[0][1], 0.037045878, 1e-7);
	TestEqual(TEXT("The inertia matrix is symmetric"), Compound.Inertia[1][0], Compound.Inertia[0][1], 1e-12);

	FVector Moments;
	FQuat Axes;
	Compound.GetPrincipal(Moments, Axes);
	TestEqual(TEXT("Principal moments"), Sorted(Moments), FVector(0.210620119, 0.22759723, 0.339546166), 1e-7);

	// Putting the principal moments back on their axes gives the same body.
	const FMjcfMassProperties Rebuilt = FMjcfMassProperties::FromPrincipal(Compound.Mass, Compound.CenterOfMass, Axes, Moments);
	for (int32 Row = 0; Row < 3; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			TestEqual(FString::Printf(TEXT("Rebuilt inertia [%d][%d]"), Row, Column), Rebuilt.Inertia[Row][Column], Compound.Inertia[Row][Column], 1e-9);
		}
	}

	// The pendulum of pendulum.xml: a 1 kg ball of radius 0.02 m, 0.5 m from a hinge about Y.
	const FMjcfMassProperties Bob = FMjcfMassProperties::Sphere(0.02, 1000).WithMass(1).Transformed(FTransform(FVector(0, 0, -0.5)));
	TestEqual(TEXT("Inertia about a hinge away from the center of mass"), Bob.InertiaAbout(FVector::ZeroVector, FVector::YAxisVector), 0.25016, 1e-9);
	TestEqual(TEXT("Inertia about an axis through the center of mass"), Bob.InertiaAbout(FVector(0, 0, -0.5), FVector::ZAxisVector), 0.00016, 1e-9);
	return true;
}

#endif
