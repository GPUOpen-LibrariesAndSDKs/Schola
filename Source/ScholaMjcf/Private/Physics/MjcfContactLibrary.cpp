// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Physics/MjcfContactLibrary.h"

#include "Engine/Engine.h"
#include "Engine/World.h"
#include "PBDRigidsSolver.h"
#include "Physics/Experimental/PhysScene_Chaos.h"

bool UMjcfContactLibrary::SetContactFrictionIterations(const UObject* WorldContextObject, int32 PositionIterations, int32 VelocityIterations)
{
	if (PositionIterations < 0 || VelocityIterations < 0 || !IsInGameThread() || !GEngine || !IsValid(WorldContextObject))
	{
		return false;
	}

	UWorld* World = GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::ReturnNull);
	FPhysScene* Scene = World ? World->GetPhysicsScene() : nullptr;
	Chaos::FPhysicsSolver* Solver = Scene ? Scene->GetSolver() : nullptr;
	if (!Solver)
	{
		return false;
	}

	Solver->EnqueueCommandImmediate([Solver, PositionIterations, VelocityIterations]()
	{
		auto& Contacts = Solver->GetEvolution()->GetCollisionConstraints();
		Contacts.SetPositionFrictionIterations(PositionIterations);
		Contacts.SetVelocityFrictionIterations(VelocityIterations);
	});
	return true;
}
