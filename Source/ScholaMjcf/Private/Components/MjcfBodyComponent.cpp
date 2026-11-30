// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Components/MjcfBodyComponent.h"
#include "Engine/World.h"
#include "Physics/MjcfContactSubsystem.h"
#include "Physics/PhysicsInterfaceCore.h"
#include "PhysicsEngine/BodySetup.h"

UMjcfBodyComponent::UMjcfBodyComponent()
{
	SetCollisionEnabled(ECollisionEnabled::NoCollision);
	SetGenerateOverlapEvents(false);
	SetCanEverAffectNavigation(false);
	// Marks the body's contacts as ones for UMjcfContactSubsystem to adjust.
	BodyInstance.bContactModification = true;
	// Only bodies that cancel part of their weight tick. See BeginPlay.
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = false;
	PrimaryComponentTick.TickGroup = TG_PrePhysics;
}

void UMjcfBodyComponent::BeginPlay()
{
	Super::BeginPlay();
	SetComponentTickEnabled(GravComp != 0 && GravComp != 1 && IsSimulatingPhysics());
}

void UMjcfBodyComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	if (BodyInstance.IsValidBodyInstance() && BodyInstance.bEnableGravity)
	{
		// An acceleration, so it cancels the same fraction whatever the mass. Unreal applies it on every substep of this frame.
		BodyInstance.AddForce(FVector(0, 0, -GravComp * GetWorld()->GetGravityZ()), /*bAllowSubstepping=*/true, /*bAccelChange=*/true);
	}
}

UBodySetup* UMjcfBodyComponent::GetBodySetup()
{
	if (!IsValid(BodySetup))
	{
		BodySetup = NewObject<UBodySetup>(this, NAME_None, RF_Transient);
		BodySetup->CollisionTraceFlag = CTF_UseSimpleAsComplex;
		BodySetup->AggGeom = CollisionShapes;
		// Only convex hulls have to be prepared for the physics engine, which Unreal calls cooking.
		BodySetup->bNeverNeedsCookedCollisionData = CollisionShapes.ConvexElems.IsEmpty();
		BodySetup->CreatePhysicsMeshes();
	}
	return BodySetup;
}

FBoxSphereBounds UMjcfBodyComponent::CalcBounds(const FTransform& LocalToWorld) const
{
	if (CollisionShapes.GetElementCount() == 0)
	{
		return Super::CalcBounds(LocalToWorld);
	}
	return FBoxSphereBounds(CollisionShapes.CalcAABB(LocalToWorld));
}

void UMjcfBodyComponent::OnCreatePhysicsState()
{
	Super::OnCreatePhysicsState();

	if (UMjcfContactSubsystem* Contacts = GetWorld() ? GetWorld()->GetSubsystem<UMjcfContactSubsystem>() : nullptr)
	{
		Contacts->Enable();
	}

	// Unreal has just computed the mass from the shapes at its default density. MuJoCo's values replace it, because a model's
	// collision shapes are often much simpler than the part they stand for.
	if (Mass <= 0 || !BodyInstance.IsValidBodyInstance())
	{
		return;
	}
	ApplyMass();
	// Unreal works the mass out from the shapes again when, for example, the physical material changes. The mass override
	// keeps the mass, but the center of mass and inertia go back to Unreal's, so all three are written again each time.
	MassRecalculatedHandle = BodyInstance.OnRecalculatedMassProperties().AddWeakLambda(this, [this](FBodyInstance*) { ApplyMass(); });
}

void UMjcfBodyComponent::OnDestroyPhysicsState()
{
	if (MassRecalculatedHandle.IsValid())
	{
		BodyInstance.OnRecalculatedMassProperties().Remove(MassRecalculatedHandle);
		MassRecalculatedHandle.Reset();
	}
	Super::OnDestroyPhysicsState();
}

void UMjcfBodyComponent::ApplyMass()
{
	FPhysicsCommand::ExecuteWrite(BodyInstance.GetPhysicsActor(), [this](const FPhysicsActorHandle& Actor)
	{
		if (FPhysicsInterface::IsRigidBody(Actor))
		{
			FPhysicsInterface::SetMass_AssumesLocked(Actor, Mass);
			FPhysicsInterface::SetMassSpaceInertiaTensor_AssumesLocked(Actor, Inertia);
			FPhysicsInterface::SetComLocalPose_AssumesLocked(Actor, FTransform(InertiaRotation, CenterOfMass));
		}
	});
}
