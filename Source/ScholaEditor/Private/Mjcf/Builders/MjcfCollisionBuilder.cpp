// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Mjcf/Builders/MjcfCollisionBuilder.h"
#include "Engine/StaticMesh.h"
#include "Logging/StructuredLog.h"
#include "LogScholaEditor.h"
#include "MeshDescription.h"
#include "Mjcf/Builders/MjcfHullBuilder.h"
#include "Model/MjcfModel.h"
#include "Physics/MjcfConversion.h"
#include "PhysicsEngine/AggregateGeom.h"

namespace
{
	/** MuJoCo's planes have no edge, whatever size they are drawn at. This is how far the slab that stands for one reaches, in meters. */
	constexpr double PlaneHalfSize = 500.0;

	/** How thick that slab is, in meters. Thick enough that nothing falling fast passes through it between two physics steps. */
	constexpr double PlaneThickness = 1.0;

	/** How many flat sides stand for the round side of a cylinder. */
	constexpr int32 CylinderSides = 24;

	/** How many rings of points, and points per ring, stand for an ellipsoid. */
	constexpr int32 EllipsoidRings = 7;
	constexpr int32 EllipsoidPointsPerRing = 12;

	/** A mesh's collision shape that reaches further past the mesh than this is reported, in centimeters. */
	constexpr double HullWarningDistance = 0.1;

	FTransform ToUnreal(const FTransform& Placement)
	{
		return FTransform(FMjcfConversion::ConvertRotation(Placement.GetRotation()), FMjcfConversion::ConvertPosition(Placement.GetLocation()));
	}

	/** Adds the convex hull of Points, which are in MuJoCo's units in the geom's frame. */
	void AddConvex(TConstArrayView<FVector> Points, const FTransform& Placement, FKAggregateGeom& Shapes)
	{
		FKConvexElem& Convex = Shapes.ConvexElems.AddDefaulted_GetRef();
		for (const FVector& Point : Points)
		{
			Convex.VertexData.Add(FMjcfConversion::ConvertPosition(Placement.TransformPositionNoScale(Point)));
		}
		Convex.UpdateElemBox();
	}

	TArray<FVector> CylinderPoints(double Radius, double HalfLength)
	{
		TArray<FVector> Points;
		for (int32 Side = 0; Side < CylinderSides; ++Side)
		{
			const double Angle = UE_DOUBLE_TWO_PI * Side / CylinderSides;
			Points.Emplace(Radius * FMath::Cos(Angle), Radius * FMath::Sin(Angle), HalfLength);
			Points.Emplace(Radius * FMath::Cos(Angle), Radius * FMath::Sin(Angle), -HalfLength);
		}
		return Points;
	}

	TArray<FVector> EllipsoidPoints(const FVector& Radii)
	{
		TArray<FVector> Points = { FVector(0, 0, Radii.Z), FVector(0, 0, -Radii.Z) };
		for (int32 Ring = 1; Ring <= EllipsoidRings; ++Ring)
		{
			const double Latitude = UE_DOUBLE_PI * Ring / (EllipsoidRings + 1);
			for (int32 Point = 0; Point < EllipsoidPointsPerRing; ++Point)
			{
				const double Longitude = UE_DOUBLE_TWO_PI * Point / EllipsoidPointsPerRing;
				Points.Add(Radii * FVector(FMath::Sin(Latitude) * FMath::Cos(Longitude), FMath::Sin(Latitude) * FMath::Sin(Longitude), FMath::Cos(Latitude)));
			}
		}
		return Points;
	}
} // namespace

bool FMjcfCollisionBuilder::Collides(const FMjcfGeom& Geom)
{
	return Geom.ConType != 0 || Geom.ConAffinity != 0;
}

bool FMjcfCollisionBuilder::AddShape(const FMjcfGeom& Geom, const FTransform& Placement, const UStaticMesh* Mesh, FKAggregateGeom& Shapes)
{
	// These shapes look the same mirrored, so only where they are needs converting to Unreal's axes.
	const FVector Size = Geom.Size * FMjcfConversion::CentimetersPerMeter;
	switch (Geom.Type)
	{
		case EMjcfGeomType::Box:
		{
			FKBoxElem& Box = Shapes.BoxElems.Emplace_GetRef(float(2 * Size.X), float(2 * Size.Y), float(2 * Size.Z));
			Box.SetTransform(ToUnreal(Placement));
			return true;
		}
		case EMjcfGeomType::Sphere:
		{
			FKSphereElem& Sphere = Shapes.SphereElems.Emplace_GetRef(float(Size.X));
			Sphere.Center = ToUnreal(Placement).GetLocation();
			return true;
		}
		case EMjcfGeomType::Capsule:
		{
			FKSphylElem& Capsule = Shapes.SphylElems.Emplace_GetRef(float(Size.X), float(2 * Size.Y));
			Capsule.SetTransform(ToUnreal(Placement));
			return true;
		}
		case EMjcfGeomType::Plane:
		{
			const double Thickness = PlaneThickness * FMjcfConversion::CentimetersPerMeter;
			const double Width = 2 * PlaneHalfSize * FMjcfConversion::CentimetersPerMeter;
			FKBoxElem& Slab = Shapes.BoxElems.Emplace_GetRef(float(Width), float(Width), float(Thickness));
			Slab.SetTransform(FTransform(FVector(0, 0, -Thickness / 2)) * ToUnreal(Placement));
			return true;
		}
		case EMjcfGeomType::Cylinder:
			AddConvex(CylinderPoints(Geom.Size.X, Geom.Size.Y), Placement, Shapes);
			return true;
		case EMjcfGeomType::Ellipsoid:
			AddConvex(EllipsoidPoints(Geom.Size), Placement, Shapes);
			return true;
		case EMjcfGeomType::Mesh:
		{
			const TArray<FVector>* HullVertices = Mesh ? &GetMeshInfo(*Mesh).HullVertices : nullptr;
			if (!HullVertices || HullVertices->IsEmpty())
			{
				return false;
			}
			// The asset is already in Unreal's units and axes.
			const FTransform UnrealPlacement = ToUnreal(Placement);
			FKConvexElem& Convex = Shapes.ConvexElems.AddDefaulted_GetRef();
			for (const FVector& Vertex : *HullVertices)
			{
				Convex.VertexData.Add(UnrealPlacement.TransformPositionNoScale(Vertex));
			}
			Convex.UpdateElemBox();
			return true;
		}
		default:
			return false;
	}
}

FMjcfMassProperties FMjcfCollisionBuilder::GetMass(const FMjcfGeom& Geom, const UStaticMesh* Mesh)
{
	FMjcfMassProperties Solid;
	switch (Geom.Type)
	{
		case EMjcfGeomType::Sphere:
			Solid = FMjcfMassProperties::Sphere(Geom.Size.X, Geom.Density);
			break;
		case EMjcfGeomType::Capsule:
			Solid = FMjcfMassProperties::Capsule(Geom.Size.X, Geom.Size.Y, Geom.Density);
			break;
		case EMjcfGeomType::Ellipsoid:
			Solid = FMjcfMassProperties::Ellipsoid(Geom.Size, Geom.Density);
			break;
		case EMjcfGeomType::Cylinder:
			Solid = FMjcfMassProperties::Cylinder(Geom.Size.X, Geom.Size.Y, Geom.Density);
			break;
		case EMjcfGeomType::Box:
			Solid = FMjcfMassProperties::Box(Geom.Size, Geom.Density);
			break;
		case EMjcfGeomType::Mesh:
			if (Mesh)
			{
				const FMjcfMassProperties& UnitDensity = GetMeshInfo(*Mesh).Solid;
				Solid = UnitDensity.WithMass(UnitDensity.Mass * Geom.Density);
			}
			break;
		default:
			break;
	}
	return Geom.Mass ? Solid.WithMass(*Geom.Mass) : Solid;
}

const FMjcfCollisionBuilder::FMeshInfo& FMjcfCollisionBuilder::GetMeshInfo(const UStaticMesh& Mesh)
{
	if (const FMeshInfo* Found = MeshInfos.Find(&Mesh))
	{
		return *Found;
	}
	FMeshInfo& Info = MeshInfos.Add(&Mesh);
	const FMeshDescription* Description = Mesh.GetMeshDescription(0);
	if (!Description)
	{
		return Info;
	}

	// Vertex IDs can have gaps, so the triangles index a packed copy of the positions.
	TArray<FVector> Positions;
	TMap<FVertexID, int32> PackedIndices;
	for (const FVertexID Vertex : Description->Vertices().GetElementIDs())
	{
		PackedIndices.Add(Vertex, Positions.Num());
		Positions.Add(FVector(Description->GetVertexPosition(Vertex)));
	}
	TArray<int32> Indices;
	for (const FTriangleID Triangle : Description->Triangles().GetElementIDs())
	{
		for (const FVertexID Vertex : Description->GetTriangleVertices(Triangle))
		{
			Indices.Add(PackedIndices[Vertex]);
		}
	}

	// Unreal's physics changes the shape of a finely modeled hull, so the mesh gets one made for it rather than its own.
	double Outside = 0;
	Info.HullVertices = MjcfHullBuilder::Build(Positions, &Outside);
	if (Outside > HullWarningDistance && !bReportedHull)
	{
		bReportedHull = true;
		UE_LOGFMT(LogScholaEditor, Warning, "The collision shapes of meshes such as \"{0}\" reach past the mesh, here by up to {1} cm, where the mesh has faces under {2} degrees apart, which Unreal's physics can't tell apart (reported once)",
			Mesh.GetName(), FString::Printf(TEXT("%.2f"), Outside), MjcfHullBuilder::MinFaceAngle);
	}

	// Converting a position from Unreal back to MuJoCo is the same mirroring, with meters per centimeter instead.
	TArray<FVector> MujocoPositions;
	for (const FVector& Position : Positions)
	{
		MujocoPositions.Add(FMjcfConversion::ConvertPosition(Position) / FMath::Square(FMjcfConversion::CentimetersPerMeter));
	}
	Info.Solid = FMjcfMassProperties::Mesh(MujocoPositions, Indices, 1.0);
	return Info;
}
