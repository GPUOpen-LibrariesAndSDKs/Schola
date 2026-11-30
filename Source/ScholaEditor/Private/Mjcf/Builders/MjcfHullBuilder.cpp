// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Mjcf/Builders/MjcfHullBuilder.h"
#include "CompGeom/ConvexHull3.h"
#include "Spatial/PointHashGrid3.h"

namespace
{
	using UE::Geometry::FConvexHull3d;
	using UE::Geometry::FIndex3i;
	using UE::Geometry::TPointHashGrid3d;

	/** Triangles of the true hull this close in direction to the largest one they are joined to are one flat face, in degrees. */
	constexpr double FlatAngle = 0.05;

	/** The first faces chosen are at least this far apart in direction, in degrees, which gives a solid of roughly the right shape. */
	constexpr double FirstFaceAngle = 15.0;

	/** Faces are added until the hull is nowhere further outside the true one than this, in centimeters. */
	constexpr double Tolerance = 0.002;

	/** Corners closer together than this are one corner, in centimeters. */
	constexpr double WeldDistance = 0.001;

	/** Past this many faces, each one costs more time in every collision than the accuracy it adds is worth. */
	constexpr int32 MaxFaces = 512;

	/** A flat face of the true hull: every point of the hull is on the plane or behind it. */
	struct FFace
	{
		FVector Normal;
		double Offset;
		double Area;
	};

	/** The solid inside a set of faces. */
	struct FSolid
	{
		TArray<FVector> Corners;

		/** How many corners the face with the most corners has. */
		int32 MostCorners = 0;
	};

	/**
	 * Finds the corners of the hull of Points, a point inside it, and its flat faces, largest first. False when the points
	 * have no volume.
	 */
	bool FindFaces(TConstArrayView<FVector> Points, TArray<FVector>& OutCorners, FVector& OutInside, TArray<FFace>& OutFaces)
	{
		FConvexHull3d Hull;
		Hull.bSaveTriangleNeighbors = true;
		if (!Hull.Solve(Points))
		{
			return false;
		}
		const TArray<FIndex3i>& Triangles = Hull.GetTriangles();
		const TArray<FIndex3i>& Neighbors = Hull.GetTriangleNeighbors();

		TSet<int32> OnHull;
		for (const FIndex3i& Triangle : Triangles)
		{
			OnHull.Append({ Triangle.A, Triangle.B, Triangle.C });
		}
		OutInside = FVector::ZeroVector;
		for (const int32 Index : OnHull)
		{
			OutCorners.Add(Points[Index]);
			OutInside += Points[Index] / OnHull.Num();
		}

		TArray<FVector> Normals;
		TArray<double> Areas;
		TArray<int32> LargestFirst;
		for (const FIndex3i& Triangle : Triangles)
		{
			const FVector Cross = FVector::CrossProduct(Points[Triangle.B] - Points[Triangle.A], Points[Triangle.C] - Points[Triangle.A]);
			const FVector Normal = Cross.GetSafeNormal(0.0);
			Normals.Add(FVector::DotProduct(Normal, Points[Triangle.A] - OutInside) < 0 ? -Normal : Normal);
			Areas.Add(Cross.Size() / 2);
			LargestFirst.Add(LargestFirst.Num());
		}
		LargestFirst.Sort([&Areas](int32 A, int32 B) { return Areas[A] > Areas[B]; });

		// A flat face with more than three corners is several triangles of the hull. They are gathered outward from the largest.
		const double FlatDot = FMath::Cos(FMath::DegreesToRadians(FlatAngle));
		TArray<bool> bGathered;
		bGathered.SetNumZeroed(Triangles.Num());
		TArray<int32> Open;
		for (const int32 Seed : LargestFirst)
		{
			if (bGathered[Seed] || Areas[Seed] <= 0)
			{
				continue;
			}
			bGathered[Seed] = true;
			Open.Add(Seed);
			FVector Sum = FVector::ZeroVector;
			double Area = 0;
			while (!Open.IsEmpty())
			{
				const int32 Triangle = Open.Pop();
				Sum += Areas[Triangle] * Normals[Triangle];
				Area += Areas[Triangle];
				for (int32 Side = 0; Side < 3; ++Side)
				{
					const int32 Neighbor = Neighbors[Triangle][Side];
					if (Neighbor >= 0 && !bGathered[Neighbor] && FVector::DotProduct(Normals[Neighbor], Normals[Seed]) > FlatDot)
					{
						bGathered[Neighbor] = true;
						Open.Add(Neighbor);
					}
				}
			}
			FFace& Face = OutFaces.AddDefaulted_GetRef();
			Face.Normal = Sum.GetSafeNormal(0.0);
			Face.Area = Area;
			Face.Offset = -UE_DOUBLE_BIG_NUMBER;
			for (const FVector& Corner : OutCorners)
			{
				Face.Offset = FMath::Max(Face.Offset, FVector::DotProduct(Face.Normal, Corner));
			}
		}
		OutFaces.Sort([](const FFace& A, const FFace& B) { return A.Area > B.Area; });
		return true;
	}

	/** Whether Face is within the angle whose cosine is MinDot of one of the Picked faces. */
	bool IsNear(TConstArrayView<FFace> Faces, TConstArrayView<int32> Picked, int32 Face, double MinDot)
	{
		return Picked.ContainsByPredicate([&](int32 Other) { return FVector::DotProduct(Faces[Other].Normal, Faces[Face].Normal) > MinDot; });
	}

	/** How far the solid with these corners reaches past the face. */
	double GetOutside(const FFace& Face, TConstArrayView<FVector> Corners)
	{
		double Outside = -UE_DOUBLE_BIG_NUMBER;
		for (const FVector& Corner : Corners)
		{
			Outside = FMath::Max(Outside, FVector::DotProduct(Face.Normal, Corner));
		}
		return Outside - Face.Offset;
	}

	/**
	 * Finds the solid inside the Picked faces. False if they don't enclose one.
	 *
	 * @param Inside A point inside the true hull, and so inside every face.
	 */
	bool Intersect(TConstArrayView<FFace> Faces, TConstArrayView<int32> Picked, const FVector& Inside, FSolid& Out)
	{
		// Seen from a point inside, each face is the point along its normal at one over its distance. The hull of those points
		// has a triangle for every corner of the solid, between the three faces that meet there, and that triangle's plane
		// gives the corner. Faces that don't touch the solid end up inside that hull.
		TArray<FVector> Duals;
		FVector Center = FVector::ZeroVector;
		for (const int32 Face : Picked)
		{
			const double Distance = Faces[Face].Offset - FVector::DotProduct(Faces[Face].Normal, Inside);
			if (Distance <= UE_DOUBLE_SMALL_NUMBER)
			{
				return false;
			}
			Duals.Add(Faces[Face].Normal / Distance);
			Center += Duals.Last() / Picked.Num();
		}
		FConvexHull3d Hull;
		if (!Hull.Solve(TArrayView<const FVector>(Duals)))
		{
			return false;
		}

		Out.Corners.Reset();
		TPointHashGrid3d<int32> Welded(WeldDistance, INDEX_NONE);
		TArray<TArray<int32, TInlineAllocator<MjcfHullBuilder::MaxFaceCorners + 1>>> FaceCorners;
		FaceCorners.SetNum(Picked.Num());
		for (const FIndex3i& Triangle : Hull.GetTriangles())
		{
			const FVector EdgeB = Duals[Triangle.B] - Duals[Triangle.A];
			const FVector EdgeC = Duals[Triangle.C] - Duals[Triangle.A];
			FVector Normal = FVector::CrossProduct(EdgeB, EdgeC);
			// Where more than three faces meet in a corner, the triangles between them can be slivers, which point nowhere in
			// particular. The other triangles of that corner give it.
			if (Normal.SizeSquared() < 1e-20 * FMath::Square(FMath::Max3(EdgeB.SizeSquared(), EdgeC.SizeSquared(), (EdgeC - EdgeB).SizeSquared())))
			{
				continue;
			}
			if (FVector::DotProduct(Normal, Duals[Triangle.A] - Center) < 0)
			{
				Normal = -Normal;
			}
			// The faces enclose a solid only if the inside point is inside the hull of their points.
			const double Height = FVector::DotProduct(Normal, Duals[Triangle.A]);
			if (Height <= 0)
			{
				return false;
			}
			const FVector Corner = Inside + Normal / Height;

			// Corners where more than three faces meet are found once for each triangle between those faces.
			int32 Index = Welded.FindNearestInRadius(Corner, WeldDistance, [&](int32 Other) { return FVector::DistSquared(Out.Corners[Other], Corner); }).Key;
			if (Index == INDEX_NONE)
			{
				Index = Out.Corners.Add(Corner);
				Welded.InsertPointUnsafe(Index, Corner);
			}
			FaceCorners[Triangle.A].AddUnique(Index);
			FaceCorners[Triangle.B].AddUnique(Index);
			FaceCorners[Triangle.C].AddUnique(Index);
		}
		Out.MostCorners = 0;
		for (const auto& Corners : FaceCorners)
		{
			Out.MostCorners = FMath::Max(Out.MostCorners, Corners.Num());
		}
		return Out.Corners.Num() >= 4;
	}
} // namespace

TArray<FVector> MjcfHullBuilder::Build(TConstArrayView<FVector> Points, double* OutOutside)
{
	if (OutOutside)
	{
		*OutOutside = 0;
	}
	TArray<FVector> TrueCorners;
	FVector Inside;
	TArray<FFace> Faces;
	if (!FindFaces(Points, TrueCorners, Inside, Faces))
	{
		return {};
	}

	// The largest faces come first, skipping any that is close in direction to one already chosen. A thin solid needs
	// them closer together before they enclose anything.
	TArray<int32> Picked;
	FSolid Solid;
	bool bEnclosed = false;
	for (double Angle = FirstFaceAngle; !bEnclosed && Angle >= MinFaceAngle; Angle /= 2)
	{
		const double MinDot = FMath::Cos(FMath::DegreesToRadians(Angle));
		Picked.Reset();
		for (int32 Face = 0; Face < Faces.Num(); ++Face)
		{
			if (!IsNear(Faces, Picked, Face, MinDot))
			{
				Picked.Add(Face);
			}
		}
		bEnclosed = Intersect(Faces, Picked, Inside, Solid);
	}
	if (!bEnclosed || Solid.MostCorners > MaxFaceCorners)
	{
		return TrueCorners;
	}

	// Then the face that the solid reaches furthest past, over and over. Adding a face only ever makes the solid smaller, so
	// how far it reached past a face earlier is an upper limit, and is only worked out again for the face about to be added.
	struct FCandidate
	{
		double Outside;
		int32 Face;

		bool operator<(const FCandidate& Other) const { return Outside > Other.Outside; }
	};
	TArray<FCandidate> Candidates;
	for (int32 Face = 0; Face < Faces.Num(); ++Face)
	{
		const double Outside = GetOutside(Faces[Face], Solid.Corners);
		if (Outside > Tolerance)
		{
			Candidates.HeapPush(FCandidate{ Outside, Face });
		}
	}
	const double MinDot = FMath::Cos(FMath::DegreesToRadians(MinFaceAngle));
	while (Picked.Num() < MaxFaces && !Candidates.IsEmpty())
	{
		FCandidate Candidate;
		Candidates.HeapPop(Candidate, EAllowShrinking::No);
		Candidate.Outside = GetOutside(Faces[Candidate.Face], Solid.Corners);
		if (Candidate.Outside <= Tolerance)
		{
			continue;
		}
		if (!Candidates.IsEmpty() && Candidate.Outside < Candidates.HeapTop().Outside)
		{
			Candidates.HeapPush(Candidate);
			continue;
		}
		if (IsNear(Faces, Picked, Candidate.Face, MinDot))
		{
			continue;
		}
		Picked.Add(Candidate.Face);
		FSolid Smaller;
		if (Intersect(Faces, Picked, Inside, Smaller) && Smaller.MostCorners <= MaxFaceCorners)
		{
			Solid = MoveTemp(Smaller);
		}
		else
		{
			Picked.Pop();
		}
	}

	if (OutOutside)
	{
		for (const FFace& Face : Faces)
		{
			*OutOutside = FMath::Max(*OutOutside, GetOutside(Face, Solid.Corners));
		}
	}
	return MoveTemp(Solid.Corners);
}
