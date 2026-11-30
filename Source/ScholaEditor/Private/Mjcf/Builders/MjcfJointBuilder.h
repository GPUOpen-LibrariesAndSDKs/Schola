// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"

class UMjcfJointComponent;
struct FMjcfBody;

/** Sets up the physics constraint that stands for a body's hinge, slide, and ball joints. */
namespace MjcfJointBuilder
{
	/**
	 * Fills in Constraint's joints, free directions, and limits from Body's joints, none of which may be a free joint.
	 *
	 * One Unreal constraint has three directions to slide along and three to turn about, so it can stand for several joints
	 * as long as they line up with those: every joint axis has to be parallel or perpendicular to the others, only one hinge
	 * and one slide can use each direction, and all hinges have to turn about the same point.
	 *
	 * @param BodyLabel What to call the body in messages and in the names of unnamed joints.
	 * @param OutPlacement Where the constraint goes in the body's frame, in Unreal's units and axes.
	 * @param OutWarnings Receives what the constraint can't do exactly as MuJoCo does.
	 * @return Why the joints can't be one constraint, or an empty string. On success the constraint's joints are Body's joints
	 * in the same order. On failure it has none and holds the body still.
	 */
	FString SetUp(const FMjcfBody& Body, const FString& BodyLabel, UMjcfJointComponent& Constraint, FTransform& OutPlacement, TArray<FString>& OutWarnings);
} // namespace MjcfJointBuilder
