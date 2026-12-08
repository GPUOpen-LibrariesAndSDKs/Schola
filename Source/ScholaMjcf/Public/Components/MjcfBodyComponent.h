// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "Components/PrimitiveComponent.h"
#include "CoreMinimal.h"
#include "PhysicsEngine/AggregateGeom.h"

#include "MjcfBodyComponent.generated.h"

class UBodySetup;

/**
 * One MuJoCo body in a Blueprint generated from an MJCF file. The body's visible geoms are attached to it as child components.
 *
 * A MuJoCo body is one rigid body with any number of collision shapes, and Unreal's shape components hold one shape each, so
 * this component holds the shapes itself. A body that has joints simulates physics; one that doesn't has no shapes or mass,
 * because MuJoCo moves it as one with its parent, so the importer gives its shapes and mass to the nearest body that moves.
 */
UCLASS(ClassGroup = (Schola), meta = (BlueprintSpawnableComponent))
class SCHOLAMJCF_API UMjcfBodyComponent : public UPrimitiveComponent
{
	GENERATED_BODY()

public:
	UMjcfBodyComponent();

	/** The body's name in the MJCF file. Empty for unnamed bodies and for the world body. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FString BodyName;

	/** The collision shapes of this body and of the jointless bodies below it, in this component's frame. */
	UPROPERTY()
	FKAggregateGeom CollisionShapes;

	/** In kilograms. When 0, Unreal computes the mass, center of mass, and inertia from the shapes instead. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double Mass = 0;

	/** In centimeters, in this component's frame. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FVector CenterOfMass = FVector::ZeroVector;

	/** The inertia about the center of mass along the axes of InertiaRotation, in kg·cm². */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FVector Inertia = FVector::ZeroVector;

	/** The principal axes of inertia, in this component's frame. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	FQuat InertiaRotation = FQuat::Identity;

	/**
	 * The fraction of the body's weight that MuJoCo's gravcomp cancels. The importer turns gravity off for a body with 1;
	 * for any other value but 0, the body pushes against gravity by that fraction itself, before each physics step.
	 */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "MuJoCo")
	double GravComp = 0;

	virtual UBodySetup* GetBodySetup() override;
	virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

protected:
	virtual void BeginPlay() override;
	virtual void OnCreatePhysicsState() override;
	virtual void OnDestroyPhysicsState() override;

private:
	/** Writes Mass, CenterOfMass, and Inertia to the physics body. */
	void ApplyMass();

	/** Set while the physics body exists, so ApplyMass runs again whenever Unreal recomputes the mass. */
	FDelegateHandle MassRecalculatedHandle;

	/** Built from CollisionShapes when physics first asks for it, like the body setup of Unreal's own shape components. */
	UPROPERTY(Transient, DuplicateTransient)
	TObjectPtr<UBodySetup> BodySetup;
};
