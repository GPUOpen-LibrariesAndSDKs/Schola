// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Chaos/Convex.h"
#include "Misc/AutomationTest.h"
#include "Mjcf/Builders/MjcfHullBuilder.h"
#include "PhysicsEngine/BodySetup.h"
#include "UObject/StrongObjectPtr.h"

#if WITH_DEV_AUTOMATION_TESTS

// The hulls are checked as Unreal's physics engine, Chaos, ends up with them, since what it makes of a hull is what the
// builder is for. All lengths are in centimeters.

namespace MjcfHullBuilderTest
{
	constexpr EAutomationTestFlags Flags = EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter;

	/** A hull as Chaos has it. */
	struct FCooked
	{
		int32 NumFaces = 0;

		/** How many corners the face with the most corners has. */
		int32 MostCorners = 0;

		/** How far the corner of a face is from that face's plane at most. Chaos gives a face corners off its plane when it merges faces. */
		double OffPlane = 0;

		/** How far the points the hull was built for reach past one of its faces at most. */
		double Cut = 0;

		/** The smallest angle between two faces, in degrees. */
		double ClosestFaces = 180;

		/** Where the face that faces down is, along Z. Not a number when there is none. */
		double Bottom = NAN;
	};

	/** Has Unreal prepare a hull with these corners for Chaos, the way it does for an imported body, and measures the result. */
	bool Cook(FAutomationTestBase& Test, const TArray<FVector>& Corners, TConstArrayView<FVector> Points, FCooked& Out)
	{
		const TStrongObjectPtr<UBodySetup> Setup(NewObject<UBodySetup>());
		Setup->CollisionTraceFlag = CTF_UseSimpleAsComplex;
		FKConvexElem& Element = Setup->AggGeom.ConvexElems.AddDefaulted_GetRef();
		Element.VertexData = Corners;
		Element.UpdateElemBox();
		Setup->CreatePhysicsMeshes();
		const Chaos::FConvexPtr& Convex = Setup->AggGeom.ConvexElems[0].GetChaosConvexMesh();
		if (!Test.TestTrue(TEXT("Unreal makes a collision hull of the corners"), Convex.IsValid() && Convex->NumPlanes() >= 4))
		{
			return false;
		}

		TArray<FVector> Normals;
		Out.NumFaces = Convex->NumPlanes();
		for (int32 Face = 0; Face < Convex->NumPlanes(); ++Face)
		{
			const auto Plane = Convex->GetPlane(Face);
			const FVector Normal(Plane.Normal());
			const FVector OnPlane(Plane.X());
			Out.MostCorners = FMath::Max(Out.MostCorners, Convex->NumPlaneVertices(Face));
			for (int32 Corner = 0; Corner < Convex->NumPlaneVertices(Face); ++Corner)
			{
				const FVector Vertex(Convex->GetVertex(Convex->GetPlaneVertex(Face, Corner)));
				Out.OffPlane = FMath::Max(Out.OffPlane, FMath::Abs(FVector::DotProduct(Vertex - OnPlane, Normal)));
			}
			for (const FVector& Point : Points)
			{
				Out.Cut = FMath::Max(Out.Cut, FVector::DotProduct(Point - OnPlane, Normal));
			}
			for (const FVector& Other : Normals)
			{
				Out.ClosestFaces = FMath::Min(Out.ClosestFaces, FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(Normal, Other), -1.0, 1.0))));
			}
			Normals.Add(Normal);
			if (Normal.Z < -1 + 1e-7)
			{
				Out.Bottom = OnPlane.Z;
			}
		}
		return true;
	}

	/** Checks what holds for every built hull. */
	void TestHull(FAutomationTestBase& Test, const FCooked& Cooked, double Outside)
	{
		Test.TestTrue(FString::Printf(TEXT("No face has more than %d corners (the most is %d, of %d faces)"), MjcfHullBuilder::MaxFaceCorners, Cooked.MostCorners, Cooked.NumFaces),
			Cooked.MostCorners <= MjcfHullBuilder::MaxFaceCorners);
		Test.TestTrue(FString::Printf(TEXT("Every face's corners are on its plane (off by %.5f cm)"), Cooked.OffPlane), Cooked.OffPlane < 0.002);
		Test.TestTrue(FString::Printf(TEXT("The hull encloses every point (cuts off %.5f cm)"), Cooked.Cut), Cooked.Cut < 0.002);
		// Chaos works with less precise numbers, so its angles are a little off.
		Test.TestTrue(FString::Printf(TEXT("No two faces are closer in direction than %g degrees (the closest are %.3f)"), MjcfHullBuilder::MinFaceAngle, Cooked.ClosestFaces),
			Cooked.ClosestFaces > MjcfHullBuilder::MinFaceAngle - 0.05);
		Test.TestTrue(FString::Printf(TEXT("The hull reaches no further past the points than it has to (%.4f cm)"), Outside), Outside < 0.05);
	}
} // namespace MjcfHullBuilderTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfHullBuilderKeepsSimpleHullsTest, "Schola.Mjcf.HullBuilder.KeepsSimpleHulls", MjcfHullBuilderTest::Flags)
bool FMjcfHullBuilderKeepsSimpleHullsTest::RunTest(const FString& Parameters)
{
	// A box's corners, with points on its faces and inside it that are no part of its hull.
	const FVector HalfSize(1, 2, 3);
	TArray<FVector> Points = { FVector::ZeroVector, FVector(1, 0, 0), FVector(0, -2, 1), FVector(0.5, 0.5, 3), FVector(-0.2, 1.5, -2.5) };
	for (int32 Corner = 0; Corner < 8; ++Corner)
	{
		Points.Add(HalfSize * FVector(Corner & 1 ? 1 : -1, Corner & 2 ? 1 : -1, Corner & 4 ? 1 : -1));
	}
	double Outside = -1;
	const TArray<FVector> Hull = MjcfHullBuilder::Build(Points, &Outside);
	TestEqual(TEXT("A box's hull has its eight corners"), Hull.Num(), 8);
	for (const FVector& Corner : Hull)
	{
		TestTrue(FString::Printf(TEXT("Corner %s is a corner of the box"), *Corner.ToString()), Corner.GetAbs().Equals(HalfSize, 1e-9));
	}
	TestEqual(TEXT("which is exactly the box"), Outside, 0.0, 1e-9);

	const TArray<FVector> Flat = { FVector(0, 0, 1), FVector(1, 0, 1), FVector(0, 1, 1), FVector(1, 1, 1), FVector(0.5, 2, 1) };
	TestTrue(TEXT("Points in one plane have no hull"), MjcfHullBuilder::Build(Flat).IsEmpty());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfHullBuilderLimitsFaceCornersTest, "Schola.Mjcf.HullBuilder.LimitsFaceCorners", MjcfHullBuilderTest::Flags)
bool FMjcfHullBuilderLimitsFaceCornersTest::RunTest(const FString& Parameters)
{
	using namespace MjcfHullBuilderTest;

	// A disc with 64 sides, standing on Z = 0. Chaos would hold it up with the first 32 corners of its base, which are on
	// one half of it.
	constexpr int32 Sides = 64;
	constexpr double Radius = 3;
	constexpr double Height = 2;
	TArray<FVector> Points;
	for (int32 Side = 0; Side < Sides; ++Side)
	{
		const double Angle = UE_DOUBLE_TWO_PI * Side / Sides;
		Points.Emplace(Radius * FMath::Cos(Angle), Radius * FMath::Sin(Angle), 0);
		Points.Emplace(Radius * FMath::Cos(Angle), Radius * FMath::Sin(Angle), Height);
	}
	double Outside = 0;
	const TArray<FVector> Hull = MjcfHullBuilder::Build(Points, &Outside);
	FCooked Cooked;
	if (!Cook(*this, Hull, Points, Cooked))
	{
		return false;
	}
	TestHull(*this, Cooked, Outside);
	TestEqual(TEXT("The base stays where it is"), Cooked.Bottom, 0.0, 1e-4);
	TestEqual(TEXT("The base keeps as many corners as Chaos uses"), Cooked.MostCorners, MjcfHullBuilder::MaxFaceCorners);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfHullBuilderKeepsFlatBaseTest, "Schola.Mjcf.HullBuilder.KeepsFlatBase", MjcfHullBuilderTest::Flags)
bool FMjcfHullBuilderKeepsFlatBaseTest::RunTest(const FString& Parameters)
{
	using namespace MjcfHullBuilderTest;

	// A disc standing on Z = 0 whose lower edge is rounded off in steps of 0.6 degrees, as a modeling tool exports it. The
	// faces of the first step are close enough in direction to the base for Chaos to merge them with it, which tilts the
	// base it ends up with.
	constexpr int32 Sides = 48;
	constexpr int32 Steps = 150;
	constexpr double Radius = 3;
	constexpr double Height = 2;
	constexpr double EdgeRadius = 0.5;
	TArray<FVector> Points;
	for (int32 Side = 0; Side < Sides; ++Side)
	{
		const FVector Outward(FMath::Cos(UE_DOUBLE_TWO_PI * Side / Sides), FMath::Sin(UE_DOUBLE_TWO_PI * Side / Sides), 0);
		Points.Add(Radius * Outward + FVector(0, 0, Height));
		for (int32 Step = 0; Step <= Steps; ++Step)
		{
			const double Angle = UE_DOUBLE_HALF_PI * Step / Steps;
			Points.Add((Radius - EdgeRadius + EdgeRadius * FMath::Sin(Angle)) * Outward + FVector(0, 0, EdgeRadius - EdgeRadius * FMath::Cos(Angle)));
		}
	}
	double Outside = 0;
	const TArray<FVector> Hull = MjcfHullBuilder::Build(Points, &Outside);
	FCooked Cooked;
	if (!Cook(*this, Hull, Points, Cooked))
	{
		return false;
	}
	TestHull(*this, Cooked, Outside);
	TestEqual(TEXT("The base stays flat and where it is"), Cooked.Bottom, 0.0, 1e-4);
	return true;
}

#endif
