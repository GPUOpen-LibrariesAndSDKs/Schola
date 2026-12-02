// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Mjcf/Builders/MjcfCollisionBuilder.h"
#include "Physics/MjcfMassProperties.h"
#include "PhysicsEngine/AggregateGeom.h"

class FMjcfMaterialBuilder;
class UBlueprint;
class UMaterialInterface;
class UPhysicalMaterial;
class UMjcfJointComponent;
class USCS_Node;
class UStaticMesh;
struct FMjcfBody;
struct FMjcfGeom;
struct FMjcfModel;

/**
 * Builds the Actor Blueprint that assembles a model: one body component per MuJoCo body, nested like the bodies, with the geoms
 * MuJoCo shows by default attached as static mesh components. Primitive geoms use the engine's basic shapes, except planes,
 * which get their own meshes so that textures can repeat across them. Rough collision copies of parts that other geoms already
 * show are left out, since they would show through the detailed ones.
 *
 * Physics follows MuJoCo: a body with joints is simulated and joined to its parent by a constraint, a body without joints
 * moves with its parent, and bodies that reach the world without a joint never move. Geoms that can collide become collision
 * shapes, and actuators become an actuator component.
 */
class FMjcfBlueprintBuilder
{
public:
	/**
	 * @param Meshes The imported mesh assets, by MJCF mesh name.
	 * @param Folder Where plane meshes go.
	 * @param UsedNames Asset names already taken in Folder.
	 * @param OutAssets Receives the plane meshes.
	 */
	FMjcfBlueprintBuilder(const FMjcfModel& Model, const TMap<FString, UStaticMesh*>& Meshes, FMjcfMaterialBuilder& Materials, const FString& Folder,
		TSet<FString>& UsedNames, TArray<UObject*>& OutAssets);

	/** Creates the Blueprint Name in Package, or replaces the components of the one already there, and compiles it. */
	UBlueprint* Build(UObject* Package, FName Name);

private:
	/**
	 * What Unreal simulates as one rigid body: the world body or a body with joints, together with every body below it that
	 * has no joints of its own, since those can't move relative to it.
	 */
	struct FPhysicsBody
	{
		USCS_Node* Node = nullptr;
		FString Label;

		/** False for the world body, which stays where it is. */
		bool bMoves = false;

		/** The collision shapes of all of its bodies, in the frame of Node. */
		FKAggregateGeom Shapes;

		/** The geoms that Shapes came from, which decide the body's friction. */
		TArray<const FMjcfGeom*> CollidingGeoms;

		/** The mass of all of its bodies, in the frame of Node and in MuJoCo's units. */
		FMjcfMassProperties Mass;
	};

	/**
	 * Adds Body and the bodies below it.
	 *
	 * @param Owner The physics body that Body's parent is part of, or null for the world body.
	 * @param ParentPlacement Where Body's parent is in Owner's frame, in MuJoCo's units and axes.
	 * @return The mass of Body and everything below it, in the frame of Body's parent and in MuJoCo's units.
	 */
	FMjcfMassProperties AddBody(const FMjcfBody& Body, USCS_Node* ParentNode, FPhysicsBody* Owner, const FTransform& ParentPlacement);

	/**
	 * Finds the geoms that only stand in for their part in collisions, which aren't drawn. Models such as robosuite's give each
	 * part detailed visual geoms and a rough collision geom in the same place, in a group MuJoCo shows by default; their own
	 * viewers hide that group. A geom is a stand-in when every geom in its group collides, and geoms of another group draw
	 * the same rigid part. Geoms placed directly in the world, such as floors, are always drawn.
	 */
	void FindCollisionStandIns();

	/** Whether MuJoCo draws Geom by default. */
	bool IsShownByDefault(const FMjcfGeom& Geom) const;

	/** Adds the static mesh components that show Geom. */
	void AddGeom(const FMjcfGeom& Geom, const FString& BodyLabel, USCS_Node& BodyNode);

	/** Adds Geom's collision shape to PhysicsBody. Placement is where Geom's body is in PhysicsBody's frame. */
	void AddCollision(const FMjcfGeom& Geom, const FString& BodyLabel, const FTransform& Placement, FPhysicsBody& PhysicsBody);

	/** Returns the mass of Body alone, in its own frame: its <inertial>, or the sum of its geoms. */
	FMjcfMassProperties GetBodyMass(const FMjcfBody& Body);

	/** Adds the constraint for Body's joints between BodyNode and Parent. Returns null for a body with a free joint, which needs none. */
	UMjcfJointComponent* AddJoints(const FMjcfBody& Body, const FString& BodyLabel, USCS_Node& BodyNode, const FPhysicsBody& Parent);

	/**
	 * Records the largest sliding friction at each geom priority, to tell how MuJoCo would resolve contacts between them.
	 * Unreal gives a whole physics body one material, and combines the materials of two bodies by the larger of their combine
	 * modes (Average < Min < Multiply < Max), so MuJoCo's rule is approximated; see GetFrictionMaterial.
	 */
	void FindFrictionPriorities(const FMjcfBody& Body);

	/**
	 * Returns the physical material for a body with these colliding geoms: the sliding friction of its highest-priority geoms,
	 * which MuJoCo uses over a lower-priority geom's, combined by taking the larger value like MuJoCo does for equal
	 * priorities. When the model has priorities, a body whose friction is below that of lower priorities combines by Min and
	 * the lowest priorities by Average, so that body's value wins; otherwise every body combines by Max, which is exact.
	 * Torsional and rolling friction aren't supported.
	 */
	UPhysicalMaterial* GetFrictionMaterial(const TArray<const FMjcfGeom*>& Geoms);

	/** Gives the body component its collision shapes and mass, and makes it simulate if it moves. */
	void FinishPhysicsBody(FPhysicsBody& PhysicsBody, const FMjcfBody& Body);

	/** Adds a constraint for each <contact><exclude>, whose only effect is that its two bodies don't collide. */
	void AddContactExcludes();

	/** Adds the component that holds the model's actuators. */
	void AddActuators();

	/** Warns about project settings that make the model behave differently than in MuJoCo. */
	void CheckPhysicsSettings();

	USCS_Node* AddNode(UClass* Class, const FString& Name, USCS_Node* ParentNode, const FTransform& Transform);
	void AddShape(USCS_Node& ParentNode, const FString& Name, UStaticMesh* Mesh, const FTransform& Transform, UMaterialInterface* Material);

	/** Adds Shape scaled and centered to fill a box HalfExtent centimeters across each way, before Transform. */
	void AddFittedShape(USCS_Node& ParentNode, const FString& Name, UStaticMesh* Shape, const FVector& HalfExtent, const FTransform& Transform,
		UMaterialInterface* Material);

	UStaticMesh* GetPlaneMesh(const FMjcfGeom& Geom, const FString& Label);

	/** Returns true the first time it is called with Key, for warnings that would otherwise repeat for every geom or joint. */
	bool IsFirstReport(const TCHAR* Key);

	const FMjcfModel& Model;
	const TMap<FString, UStaticMesh*>& Meshes;
	FMjcfMaterialBuilder& Materials;
	FString Folder;
	TSet<FString>& UsedNames;
	TArray<UObject*>& Assets;

	UBlueprint* Blueprint = nullptr;
	UStaticMesh* Cube = nullptr;
	UStaticMesh* Sphere = nullptr;
	UStaticMesh* Cylinder = nullptr;
	TMap<FString, UStaticMesh*> Planes;
	int32 UnnamedBodies = 0;
	TSet<FString> Reported;

	FMjcfCollisionBuilder Collision;

	/** The largest sliding friction of the colliding geoms at each priority. */
	TMap<int32, double> FrictionByPriority;

	/** Whether some higher priority has less friction than a lower one, so its value must override the larger one. */
	bool bPriorityLowersFriction = false;

	TMap<FString, UPhysicalMaterial*> FrictionMaterials;

	/** The geoms FindCollisionStandIns found, which collide but aren't drawn. */
	TSet<const FMjcfGeom*> CollisionStandIns;

	/** The node of the physics body that each named MuJoCo body is part of. */
	TMap<FString, USCS_Node*> PhysicsNodes;

	/** What actuators need to know about the hinge and slide joints, by MuJoCo joint name. */
	struct FJointInfo
	{
		FName Name;
		double Inertia = 0;
	};
	TMap<FString, FJointInfo> Joints;

	int32 NumMovingBodies = 0;
};
