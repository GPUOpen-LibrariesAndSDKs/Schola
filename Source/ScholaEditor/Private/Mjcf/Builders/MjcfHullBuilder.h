// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"

/**
 * Builds convex hulls that Unreal's physics engine, Chaos, collides with as they are.
 *
 * Chaos works out a hull's faces from its corners, and changes finely modeled hulls as it does:
 * - Faces within 0.81° of each other become one face, on the plane of whichever of them Chaos reached first. Next to a
 *   rounded edge, a flat base comes out tilted and with part of its rim missing, and the body rocks and falls over on it.
 * - Only the first 32 corners of a face are used to find where it touches something, so a disc with more is held up along
 *   part of its rim only.
 *
 * The hull built here is the solid inside some of the face planes of the points' true hull: the largest faces first, and
 * then whichever plane cuts off the most, until nothing sticks out past the true hull by more than a hair. Planes too close
 * in direction for Chaos to tell apart are never both used, and neither is a plane that would give a face more than 32
 * corners. Flat faces therefore stay exactly where they are, and the hull is never smaller than the true one.
 */
namespace MjcfHullBuilder
{
	/** No face of a built hull has more corners than this. */
	constexpr int32 MaxFaceCorners = 32;

	/** No two faces of a built hull are closer in direction than this, in degrees. */
	constexpr double MinFaceAngle = 1.5;

	/**
	 * @param Points The points to enclose, in centimeters.
	 * @param OutOutside Receives how far the built hull reaches past the true one at most, in centimeters. This is more than
	 * a hair only where the true hull has large faces at a slight angle to each other, of which one is kept.
	 * @return The corners of the hull. Empty when the points all lie in one plane.
	 */
	TArray<FVector> Build(TConstArrayView<FVector> Points, double* OutOutside = nullptr);
} // namespace MjcfHullBuilder
