// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Physics/MjcfMassProperties.h"

class UStaticMesh;
struct FKAggregateGeom;
struct FMjcfGeom;

/** Turns MuJoCo geoms into Unreal collision shapes and works out what they weigh. */
class FMjcfCollisionBuilder
{
public:
	/** Whether MuJoCo lets the geom touch anything: a geom with contype and conaffinity both 0 never collides. */
	static bool Collides(const FMjcfGeom& Geom);

	/**
	 * Adds the geom's collision shape to Shapes.
	 *
	 * Boxes, spheres, and capsules become the same shapes in Unreal. Unreal has no cylinder or ellipsoid collision shapes, so
	 * those become convex hulls of points on their surface, and meshes become their convex hulls, which is also what MuJoCo
	 * collides with, less the detail that Unreal's physics gets wrong (see MjcfHullBuilder). Planes become a wide slab whose
	 * top is the plane.
	 *
	 * @param Placement The geom's frame in the frame of the component that gets the shapes, in MuJoCo's units and axes.
	 * @param Mesh The geom's static mesh, for mesh geoms.
	 * @return False if the geom has no shape Unreal can collide with, in which case nothing is added.
	 */
	bool AddShape(const FMjcfGeom& Geom, const FTransform& Placement, const UStaticMesh* Mesh, FKAggregateGeom& Shapes);

	/**
	 * Returns the geom's mass, center of mass, and inertia in the geom's frame: its mass attribute when it has one, and
	 * otherwise its volume times its density. Planes and other shapes without a volume have no mass.
	 */
	FMjcfMassProperties GetMass(const FMjcfGeom& Geom, const UStaticMesh* Mesh);

private:
	/** What the builder needs from a static mesh, which is the same for every geom that uses it. */
	struct FMeshInfo
	{
		/** The corners of the mesh's collision hull, in the asset's own space. Empty when the mesh is flat. See MjcfHullBuilder. */
		TArray<FVector> HullVertices;

		/** The solid the mesh encloses at a density of 1 kg/m³, in MuJoCo's units and axes. */
		FMjcfMassProperties Solid;
	};

	const FMeshInfo& GetMeshInfo(const UStaticMesh& Mesh);

	TMap<const UStaticMesh*, FMeshInfo> MeshInfos;

	/** Whether the warning about collision hulls that reach past their mesh has been logged, which happens once for a model. */
	bool bReportedHull = false;
};
