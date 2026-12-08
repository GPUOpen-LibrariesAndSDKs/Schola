// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"

#include "MjcfContactSubsystem.generated.h"

namespace Chaos
{
	class ISimCallbackObject;
}

/**
 * Gives light bodies imported from MJCF the friction that Unreal's physics engine, Chaos, leaves out.
 *
 * Chaos holds two touching bodies apart by moving them, and keeps count of what that took at each contact point, as a mass
 * times a distance. Friction may move the point back sideways by the friction coefficient times that much. Under
 * 0.0001 kg·cm, though, Chaos takes the point for one that isn't pressed on at all and gives it no friction. A body at rest
 * needs its mass times the distance gravity moves it in one physics step, shared between its contact points: at 240 steps a
 * second, less than the limit for bodies under about 25 g. Such a body creeps and turns where it stands, and slides down
 * any slope.
 *
 * In each contact of a body lighter than ReferenceMass, this has Chaos take both bodies to be heavier by the factor that
 * brings the lighter one up to ReferenceMass. How a contact moves two bodies depends only on how their masses compare, so
 * they move exactly as they would have. What it took to move them is larger by that factor, which puts it over the limit.
 * The impulses that Unreal reports for these contacts in hit events are larger by the same factor.
 */
UCLASS()
class UMjcfContactSubsystem : public UWorldSubsystem
{
	GENERATED_BODY()

public:
	/** In kilograms. At rest on four contact points, a body of this mass passes Chaos's limit up to about 1500 physics steps a second. */
	static constexpr double ReferenceMass = 1.0;

	/**
	 * Starts adjusting the contacts of this world's bodies that have contact modification on, as every MJCF body does. Does
	 * nothing when it has already started.
	 */
	void Enable();

	virtual void Deinitialize() override;

private:
	/** Runs on the physics thread, and belongs to the physics scene. Null until Enable. */
	Chaos::ISimCallbackObject* Callback = nullptr;
};
