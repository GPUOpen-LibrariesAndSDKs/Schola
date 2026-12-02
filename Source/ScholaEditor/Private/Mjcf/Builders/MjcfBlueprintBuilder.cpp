// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Mjcf/Builders/MjcfBlueprintBuilder.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "Components/MjcfActuatorComponent.h"
#include "Components/MjcfBodyComponent.h"
#include "Components/MjcfJointComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/Blueprint.h"
#include "Engine/BlueprintGeneratedClass.h"
#include "Engine/CollisionProfile.h"
#include "Engine/SCS_Node.h"
#include "Engine/SimpleConstructionScript.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Actor.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "LogScholaEditor.h"
#include "Mjcf/Builders/MjcfJointBuilder.h"
#include "Mjcf/Builders/MjcfMaterialBuilder.h"
#include "Mjcf/Builders/MjcfMeshBuilder.h"
#include "Mjcf/MjcfAssetUtils.h"
#include "Model/MjcfModel.h"
#include "Physics/MjcfConversion.h"
#include "PhysicalMaterials/PhysicalMaterial.h"
#include "PhysicsEngine/PhysicsSettings.h"

namespace
{
	/** How far infinite planes (size 0) extend each way, in meters. */
	constexpr double InfinitePlaneHalfSize = 50.0;

	/**
	 * The radius, in centimeters, of the shape given to physics bodies that have no collision geoms. Unreal can't simulate
	 * a body without a shape, so they get one that touches nothing.
	 */
	constexpr float PlaceholderRadius = 1.0f;

	/** How many times Unreal goes over the joints and contacts of an imported body in each physics step. Its default is 8. */
	constexpr uint8 SolverIterations = 32;

	const TCHAR* TypeName(EMjcfGeomType Type)
	{
		static const TCHAR* const Names[] = { TEXT("plane"), TEXT("hfield"), TEXT("sphere"), TEXT("capsule"), TEXT("ellipsoid"), TEXT("cylinder"), TEXT("box"), TEXT("mesh"), TEXT("sdf") };
		return Names[int32(Type)];
	}

	FString GeomLabel(const FMjcfGeom& Geom, const FString& BodyLabel)
	{
		return !Geom.Name.IsEmpty() ? Geom.Name : BodyLabel + TEXT("_") + (Geom.Type == EMjcfGeomType::Mesh ? Geom.Mesh : FString(TypeName(Geom.Type)));
	}

	/** Returns Name with every character that isn't a letter, digit, or underscore replaced, so it works as a component variable name. */
	FString VariableName(const FString& Name)
	{
		FString Result = Name;
		for (TCHAR& Char : Result)
		{
			if (!FChar::IsAlnum(Char) && Char != TEXT('_'))
			{
				Char = TEXT('_');
			}
		}
		return Result;
	}

	FTransform ToUnreal(const FVector& Position, const FQuat& Rotation)
	{
		return FTransform(FMjcfConversion::ConvertRotation(Rotation), FMjcfConversion::ConvertPosition(Position));
	}

	/** Records, for each geom group in Body and below it, whether every geom in the group collides. */
	void FindCollisionGroups(const FMjcfBody& Body, TMap<int32, bool>& OutOnlyColliding)
	{
		for (const FMjcfGeom& Geom : Body.Geoms)
		{
			bool& bOnlyColliding = OutOnlyColliding.FindOrAdd(Geom.Group, true);
			bOnlyColliding = bOnlyColliding && FMjcfCollisionBuilder::Collides(Geom);
		}
		for (const FMjcfBody& Child : Body.Bodies)
		{
			FindCollisionGroups(Child, OutOnlyColliding);
		}
	}

	/**
	 * Adds the geoms of Body and of the bodies below it that move with it, because they have no joints. The bodies with joints
	 * below them, which start rigid parts of their own, go in OutPartRoots.
	 */
	void GatherRigidPart(const FMjcfBody& Body, TArray<const FMjcfGeom*>& OutGeoms, TArray<const FMjcfBody*>& OutPartRoots)
	{
		for (const FMjcfGeom& Geom : Body.Geoms)
		{
			OutGeoms.Add(&Geom);
		}
		for (const FMjcfBody& Child : Body.Bodies)
		{
			if (Child.Joints.IsEmpty())
			{
				GatherRigidPart(Child, OutGeoms, OutPartRoots);
			}
			else
			{
				OutPartRoots.Add(&Child);
			}
		}
	}
} // namespace

FMjcfBlueprintBuilder::FMjcfBlueprintBuilder(const FMjcfModel& InModel, const TMap<FString, UStaticMesh*>& InMeshes, FMjcfMaterialBuilder& InMaterials,
	const FString& InFolder, TSet<FString>& InUsedNames, TArray<UObject*>& OutAssets)
	: Model(InModel)
	, Meshes(InMeshes)
	, Materials(InMaterials)
	, Folder(InFolder)
	, UsedNames(InUsedNames)
	, Assets(OutAssets)
{
	Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	Sphere = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere"));
	Cylinder = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
}

UBlueprint* FMjcfBlueprintBuilder::Build(UObject* Package, FName Name)
{
	Blueprint = FindObject<UBlueprint>(Package, *Name.ToString());
	const bool bCreated = Blueprint == nullptr;
	if (Blueprint)
	{
		// Children were added after their parents, so removing in reverse removes each child before its parent.
		USimpleConstructionScript* ConstructionScript = Blueprint->SimpleConstructionScript;
		TArray<USCS_Node*> OldNodes = ConstructionScript->GetAllNodes();
		for (int32 Index = OldNodes.Num() - 1; Index >= 0; --Index)
		{
			if (USCS_Node* Parent = ConstructionScript->FindParentNode(OldNodes[Index]))
			{
				Parent->RemoveChildNode(OldNodes[Index]);
			}
			else
			{
				ConstructionScript->RemoveNode(OldNodes[Index], /*bValidateSceneRootNodes=*/false);
			}
		}
		// Refreshes the skeleton class, which otherwise keeps the removed components' names taken.
		FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Blueprint);
	}
	else
	{
		if (UObject* Existing = StaticFindObject(UObject::StaticClass(), Package, *Name.ToString()))
		{
			UE_LOGFMT(LogScholaEditor, Error, "Could not create Blueprint '{0}' because a {1} already has that name", Existing->GetPathName(), Existing->GetClass()->GetName());
			return nullptr;
		}
		Blueprint = FKismetEditorUtilities::CreateBlueprint(AActor::StaticClass(), Package, Name, BPTYPE_Normal, UBlueprint::StaticClass(), UBlueprintGeneratedClass::StaticClass());
	}

	FindCollisionStandIns();
	FrictionByPriority.Reset();
	FrictionMaterials.Reset();
	bPriorityLowersFriction = false;
	FindFrictionPriorities(Model.WorldBody);
	{
		TArray<int32> Priorities;
		FrictionByPriority.GetKeys(Priorities);
		Priorities.Sort();
		double LowerMax = 0;
		for (int32 Index = 0; Index < Priorities.Num(); ++Index)
		{
			const double Friction = FrictionByPriority[Priorities[Index]];
			bPriorityLowersFriction |= Index > 0 && Friction < LowerMax;
			LowerMax = FMath::Max(LowerMax, Friction);
		}
	}
	AddBody(Model.WorldBody, nullptr, nullptr, FTransform::Identity);
	AddContactExcludes();
	AddActuators();
	CheckPhysicsSettings();
	Blueprint->SimpleConstructionScript->ValidateSceneRootNodes();
	FKismetEditorUtilities::CompileBlueprint(Blueprint);
	Blueprint->MarkPackageDirty();
	if (bCreated)
	{
		FAssetRegistryModule::AssetCreated(Blueprint);
	}
	return Blueprint;
}

FMjcfMassProperties FMjcfBlueprintBuilder::AddBody(const FMjcfBody& Body, USCS_Node* ParentNode, FPhysicsBody* Owner, const FTransform& ParentPlacement)
{
	const bool bWorld = Owner == nullptr;
	const FString Label = bWorld ? FString(TEXT("WorldBody")) : !Body.Name.IsEmpty() ? Body.Name : FString::Printf(TEXT("Body%d"), ++UnnamedBodies);
	USCS_Node* Node = AddNode(UMjcfBodyComponent::StaticClass(), Label, ParentNode, ToUnreal(Body.Position, Body.Rotation));
	CastChecked<UMjcfBodyComponent>(Node->ComponentTemplate)->BodyName = Body.Name;

	// The world body and bodies with joints are physics bodies of their own. Any other body is part of its parent's, so its
	// shapes and mass go there.
	const FTransform BodyInParent(Body.Rotation, Body.Position);
	const bool bOwnPhysicsBody = bWorld || !Body.Joints.IsEmpty();
	FPhysicsBody Own;
	Own.Node = Node;
	Own.Label = Label;
	Own.bMoves = !bWorld;
	FPhysicsBody& PhysicsBody = bOwnPhysicsBody ? Own : *Owner;
	const FTransform Placement = bOwnPhysicsBody ? FTransform::Identity : BodyInParent * ParentPlacement;
	UMjcfJointComponent* Constraint = bOwnPhysicsBody && !bWorld ? AddJoints(Body, Label, *Node, *Owner) : nullptr;
	if (!Body.Name.IsEmpty())
	{
		PhysicsNodes.Add(Body.Name, PhysicsBody.Node);
	}

	// Bodies that never move don't need a mass.
	FMjcfMassProperties Mass = PhysicsBody.bMoves ? GetBodyMass(Body) : FMjcfMassProperties();
	PhysicsBody.Mass += Mass.Transformed(Placement);
	for (const FMjcfGeom& Geom : Body.Geoms)
	{
		AddGeom(Geom, Label, *Node);
		AddCollision(Geom, Label, Placement, PhysicsBody);
	}
	for (const FMjcfBody& Child : Body.Bodies)
	{
		Mass += AddBody(Child, Node, &PhysicsBody, Placement);
	}

	// Mass is now everything a joint of this body has to move, which is what its actuators are tuned against.
	for (int32 Index = 0; Constraint && Index < Constraint->Joints.Num(); ++Index)
	{
		const FMjcfJoint& Source = Body.Joints[Index];
		FMjcfImportedJoint& Joint = Constraint->Joints[Index];
		if (Source.Type == EMjcfJointType::Ball)
		{
			continue;
		}
		Joint.Inertia = Source.Type == EMjcfJointType::Hinge ? Mass.InertiaAbout(Source.Position, Source.Axis) : Mass.Mass;
		if (!Source.Name.IsEmpty())
		{
			Joints.Add(Source.Name, { Joint.Name, Joint.Inertia });
		}
	}
	if (bOwnPhysicsBody)
	{
		// A joint's armature is inertia it adds to its own axis only, like a motor's rotor behind a gearbox. Unreal has no
		// such term, so add it to the inertia of the body the joint turns. The matrix is in the body's frame, as is the axis.
		if (!bWorld && Own.Mass.Mass > 0)
		{
			for (const FMjcfJoint& Source : Body.Joints)
			{
				const FVector Axis = Source.Axis.GetSafeNormal();
				if (Source.Type != EMjcfJointType::Hinge || Source.Armature <= 0 || Axis.IsZero())
				{
					continue;
				}
				for (int32 Row = 0; Row < 3; ++Row)
				{
					for (int32 Column = 0; Column < 3; ++Column)
					{
						Own.Mass.Inertia[Row][Column] += Source.Armature * Axis[Row] * Axis[Column];
					}
				}
			}
		}
		FinishPhysicsBody(Own, Body);
	}
	return Mass.Transformed(BodyInParent);
}

void FMjcfBlueprintBuilder::AddCollision(const FMjcfGeom& Geom, const FString& BodyLabel, const FTransform& Placement, FPhysicsBody& PhysicsBody)
{
	if (!FMjcfCollisionBuilder::Collides(Geom))
	{
		return;
	}
	const FString Label = GeomLabel(Geom, BodyLabel);
	if ((Geom.ConType != 1 || Geom.ConAffinity != 1) && IsFirstReport(TEXT("CollisionMasks")))
	{
		UE_LOGFMT(LogScholaEditor, Warning, "Geoms such as \"{0}\" use contype and conaffinity to choose what they collide with, which isn't supported; they collide with everything (reported once)", Label);
	}
	if (Geom.Type != EMjcfGeomType::Mesh && !Geom.Mesh.IsEmpty())
	{
		if (IsFirstReport(TEXT("FittedCollision")))
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Geoms such as \"{0}\" have no collision: shapes fitted to a mesh aren't supported yet (reported once)", Label);
		}
		return;
	}
	if (Geom.Type == EMjcfGeomType::Plane && PhysicsBody.bMoves)
	{
		UE_LOGFMT(LogScholaEditor, Warning, "Plane \"{0}\" has no collision because it is part of the moving body \"{1}\"; only planes that stay still are supported", Label, PhysicsBody.Label);
		return;
	}

	UStaticMesh* const* Mesh = Meshes.Find(Geom.Mesh);
	if (Geom.Type == EMjcfGeomType::Mesh && !Mesh)
	{
		// Importing the mesh already reported why it is missing.
		return;
	}
	const FTransform GeomPlacement = FTransform(Geom.Rotation, Geom.Position) * Placement;
	if (!Collision.AddShape(Geom, GeomPlacement, Mesh ? *Mesh : nullptr, PhysicsBody.Shapes))
	{
		if (Geom.Type == EMjcfGeomType::Mesh)
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Geom \"{0}\" has no collision because its mesh \"{1}\" is flat", Label, Geom.Mesh);
		}
		else if (IsFirstReport(*FString::Printf(TEXT("Collision_%s"), TypeName(Geom.Type))))
		{
			UE_LOGFMT(LogScholaEditor, Warning, "{0} geoms such as \"{1}\" have no collision: they aren't supported yet (reported once)", TypeName(Geom.Type), Label);
		}
		return;
	}
	PhysicsBody.CollidingGeoms.Add(&Geom);
	if ((Geom.Type == EMjcfGeomType::Cylinder || Geom.Type == EMjcfGeomType::Ellipsoid) && IsFirstReport(*FString::Printf(TEXT("Convex_%s"), TypeName(Geom.Type))))
	{
		UE_LOGFMT(LogScholaEditor, Warning, "{0} geoms such as \"{1}\" collide as shapes with flat sides, because Unreal has no collision shape like them (reported once)", TypeName(Geom.Type), Label);
	}
}

FMjcfMassProperties FMjcfBlueprintBuilder::GetBodyMass(const FMjcfBody& Body)
{
	if (Body.Inertial && Model.InertiaFromGeom != EMjcfInertiaFromGeom::True)
	{
		return FMjcfMassProperties::FromPrincipal(Body.Inertial->Mass, Body.Inertial->Position, Body.Inertial->Rotation, Body.Inertial->DiagInertia);
	}
	FMjcfMassProperties Mass;
	if (Model.InertiaFromGeom == EMjcfInertiaFromGeom::False)
	{
		return Mass;
	}
	// Every geom in the inertia groups counts, whether or not it is shown or collides.
	for (const FMjcfGeom& Geom : Body.Geoms)
	{
		UStaticMesh* const* Mesh = Meshes.Find(Geom.Mesh);
		const bool bCounts = Geom.Group >= Model.InertiaGroupRange.X && Geom.Group <= Model.InertiaGroupRange.Y;
		if (bCounts && (Geom.Type == EMjcfGeomType::Mesh || Geom.Mesh.IsEmpty()))
		{
			Mass += Collision.GetMass(Geom, Mesh ? *Mesh : nullptr).Transformed(FTransform(Geom.Rotation, Geom.Position));
		}
	}
	return Mass;
}

UMjcfJointComponent* FMjcfBlueprintBuilder::AddJoints(const FMjcfBody& Body, const FString& BodyLabel, USCS_Node& BodyNode, const FPhysicsBody& Parent)
{
	++NumMovingBodies;
	if (Body.Joints.ContainsByPredicate([](const FMjcfJoint& Joint) { return Joint.Type == EMjcfJointType::Free; }))
	{
		// A free body is joined to nothing.
		if (Body.Joints.Num() > 1)
		{
			UE_LOGFMT(LogScholaEditor, Error, "Body \"{0}\" moves freely, because a free joint can't be combined with other joints", BodyLabel);
		}
		return nullptr;
	}
	// Armature on hinges becomes extra body inertia in AddBody. A slide joint's would be extra mass along one axis only.
	if (Body.Joints.ContainsByPredicate([](const FMjcfJoint& Joint) { return Joint.Armature > 0 && Joint.Type != EMjcfJointType::Hinge; }) && IsFirstReport(TEXT("Armature")))
	{
		UE_LOGFMT(LogScholaEditor, Warning, "Joints such as the non-hinge joints of body \"{0}\" have armature, which is only supported on hinges; they are easier to move than in MuJoCo (reported once)", BodyLabel);
	}

	USCS_Node* Node = AddNode(UMjcfJointComponent::StaticClass(), BodyLabel + TEXT("_Joint"), &BodyNode, FTransform::Identity);
	UMjcfJointComponent* Constraint = CastChecked<UMjcfJointComponent>(Node->ComponentTemplate);
	FTransform Placement;
	TArray<FString> Warnings;
	const FString Error = MjcfJointBuilder::SetUp(Body, BodyLabel, *Constraint, Placement, Warnings);
	if (!Error.IsEmpty())
	{
		UE_LOGFMT(LogScholaEditor, Error, "Body \"{0}\" is fixed to its parent, because its joints can't be one Unreal constraint: {1}", BodyLabel, Error);
	}
	for (const FString& Warning : Warnings)
	{
		UE_LOGFMT(LogScholaEditor, Warning, "{0}", Warning);
	}
	Constraint->SetRelativeLocation_Direct(Placement.GetLocation());
	Constraint->SetRelativeRotation_Direct(Placement.Rotator());
	Constraint->ComponentName1.ComponentName = BodyNode.GetVariableName();
	Constraint->ComponentName2.ComponentName = Parent.Node->GetVariableName();
	// MuJoCo never lets a body collide with its parent, unless the parent can't move.
	Constraint->ConstraintInstance.ProfileInstance.bDisableCollision = Parent.bMoves;	return Constraint;
}

void FMjcfBlueprintBuilder::FindFrictionPriorities(const FMjcfBody& Body)
{
	for (const FMjcfGeom& Geom : Body.Geoms)
	{
		if (FMjcfCollisionBuilder::Collides(Geom))
		{
			double& Friction = FrictionByPriority.FindOrAdd(Geom.Priority, 0.0);
			Friction = FMath::Max(Friction, Geom.Friction.X);
		}
	}
	for (const FMjcfBody& Child : Body.Bodies)
	{
		FindFrictionPriorities(Child);
	}
}

UPhysicalMaterial* FMjcfBlueprintBuilder::GetFrictionMaterial(const TArray<const FMjcfGeom*>& Geoms)
{
	if (Geoms.IsEmpty())
	{
		return nullptr;
	}

	// MuJoCo uses the contact parameters of the higher-priority geom of a pair, so a body's friction is its top priority's.
	int32 Priority = TNumericLimits<int32>::Lowest();
	for (const FMjcfGeom* Geom : Geoms)
	{
		Priority = FMath::Max(Priority, Geom->Priority);
	}
	double Friction = 0;
	for (const FMjcfGeom* Geom : Geoms)
	{
		if (Geom->Priority == Priority)
		{
			Friction = FMath::Max(Friction, Geom->Friction.X);
		}
	}

	int32 LowestPriority = Priority;
	double LowerMax = 0;
	for (const TPair<int32, double>& Pair : FrictionByPriority)
	{
		LowestPriority = FMath::Min(LowestPriority, Pair.Key);
		if (Pair.Key < Priority)
		{
			LowerMax = FMath::Max(LowerMax, Pair.Value);
		}
	}
	// With no priorities in play, the larger of two frictions is exactly MuJoCo's rule. Otherwise a prioritized body must
	// override the value of the lower ones even when that is the smaller: Unreal takes the larger combine mode of two bodies,
	// so Min beats Average, and Max beats both.
	EFrictionCombineMode::Type Mode = EFrictionCombineMode::Max;
	if (bPriorityLowersFriction)
	{
		if (Priority > LowestPriority && Friction < LowerMax)
		{
			Mode = EFrictionCombineMode::Min;
		}
		else if (Priority == LowestPriority)
		{
			Mode = EFrictionCombineMode::Average;
		}
		if (IsFirstReport(TEXT("FrictionPriority")))
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Geoms have friction priorities that lower the friction of their contacts. Unreal can only approximate that: contacts of the lowest priority use the average of their friction instead of the larger (reported once)");
		}
	}

	const FString Key = FString::Printf(TEXT("%.9g %d"), Friction, int32(Mode));
	if (UPhysicalMaterial* const* Found = FrictionMaterials.Find(Key))
	{
		return *Found;
	}
	const TCHAR* ModeName = Mode == EFrictionCombineMode::Min ? TEXT("Min") : Mode == EFrictionCombineMode::Average ? TEXT("Avg") : TEXT("Max");
	const FString Name = MjcfAssetUtils::ClaimName(FString::Printf(TEXT("Friction_%s_%s"), *MjcfAssetUtils::SanitizeName(FString::SanitizeFloat(Friction)), ModeName), UsedNames);
	bool bCreated = false;
	UPhysicalMaterial* Material = MjcfAssetUtils::FindOrCreateAsset<UPhysicalMaterial>(Folder, Name, bCreated);
	FrictionMaterials.Add(Key, Material);
	if (!Material)
	{
		return nullptr;
	}
	Material->Friction = float(Friction);
	Material->StaticFriction = float(Friction);
	// MuJoCo's contacts are soft and bounce very little, unlike Unreal's default restitution of 0.3.
	Material->Restitution = 0.0f;
	Material->bOverrideFrictionCombineMode = true;
	Material->FrictionCombineMode = Mode;
	Material->MarkPackageDirty();
	if (bCreated)
	{
		FAssetRegistryModule::AssetCreated(Material);
	}
	Assets.Add(Material);
	return Material;
}

void FMjcfBlueprintBuilder::FinishPhysicsBody(FPhysicsBody& PhysicsBody, const FMjcfBody& Body)
{
	UMjcfBodyComponent* Template = CastChecked<UMjcfBodyComponent>(PhysicsBody.Node->ComponentTemplate);
	const bool bHasShapes = PhysicsBody.Shapes.GetElementCount() > 0;
	if (!bHasShapes)
	{
		PhysicsBody.Shapes.SphereElems.Emplace(PlaceholderRadius);
	}
	Template->CollisionShapes = PhysicsBody.Shapes;
	if (UPhysicalMaterial* Friction = GetFrictionMaterial(PhysicsBody.CollidingGeoms))
	{
		Template->BodyInstance.SetPhysMaterialOverride(Friction);
	}
	Template->SetCollisionProfileName(PhysicsBody.bMoves ? UCollisionProfile::PhysicsActor_ProfileName : UCollisionProfile::BlockAll_ProfileName);
	if (!bHasShapes)
	{
		Template->SetCollisionEnabled(ECollisionEnabled::PhysicsOnly);
		Template->SetCollisionResponseToAllChannels(ECR_Ignore);
	}
	if (!PhysicsBody.bMoves)
	{
		return;
	}

	Template->BodyInstance.bSimulatePhysics = true;
	Template->GravComp = Body.GravComp;
	Template->BodyInstance.bEnableGravity = Body.GravComp != 1;
	// Unreal stops simulating bodies that move slowly, which freezes a pendulum that starts near the bottom of its swing or a
	// spring that is still settling. MuJoCo simulates everything all the time. A multiplier of 0 means never sleep.
	Template->BodyInstance.SleepFamily = ESleepFamily::Custom;
	Template->BodyInstance.CustomSleepThresholdMultiplier = 0;
	// MuJoCo has no air resistance unless the model asks for it; Unreal's bodies have a little by default.
	Template->BodyInstance.LinearDamping = 0;
	Template->BodyInstance.AngularDamping = 0;
	// Unreal makes bodies harder to turn when their mass is far from their joints, which keeps stacks and chains steady but
	// makes a pendulum swing too slowly. MuJoCo uses the inertia as given.
	Template->BodyInstance.SetInertiaConditioningEnabled(false);
	// Unreal solves joints by repeating small corrections. With its default of 8 repeats, damping and friction on a hinge come
	// out weaker than asked for when the body's weight is far from the hinge, and a pendulum swings 2.5% too slowly.
	Template->BodyInstance.SetOverrideIterationCounts(true);
	Template->BodyInstance.SetPositionSolverIterationCount(SolverIterations);

	const FMjcfMassProperties& Mass = PhysicsBody.Mass;
	if (Mass.Mass <= 0)
	{
		UE_LOGFMT(LogScholaEditor, Warning, "Body \"{0}\" moves but has no mass in the MJCF file, so Unreal works one out from its collision shapes", PhysicsBody.Label);
		return;
	}
	FVector Moments;
	FQuat PrincipalAxes;
	Mass.GetPrincipal(Moments, PrincipalAxes);
	Template->Mass = Mass.Mass;
	Template->CenterOfMass = FMjcfConversion::ConvertPosition(Mass.CenterOfMass);
	Template->Inertia = FVector(FMjcfConversion::ConvertInertia(Moments.X), FMjcfConversion::ConvertInertia(Moments.Y), FMjcfConversion::ConvertInertia(Moments.Z));
	Template->InertiaRotation = FMjcfConversion::ConvertRotation(PrincipalAxes);
	// The component writes the values above to the physics body itself. This keeps the mass right if Unreal later works
	// the mass out again from the shapes, as it does when a property such as the physical material changes.
	Template->BodyInstance.SetMassOverride(float(Mass.Mass));
}

void FMjcfBlueprintBuilder::AddContactExcludes()
{
	USCS_Node* Root = Blueprint->SimpleConstructionScript->GetRootNodes()[0];
	for (const FMjcfContactExclude& Exclude : Model.ContactExcludes)
	{
		USCS_Node* const* Node1 = PhysicsNodes.Find(Exclude.Body1);
		USCS_Node* const* Node2 = PhysicsNodes.Find(Exclude.Body2);
		if (!Node1 || !Node2)
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Skipped the contact exclusion of \"{0}\" and \"{1}\" because there is no body called \"{2}\"", Exclude.Body1, Exclude.Body2, Node1 ? Exclude.Body2 : Exclude.Body1);
			continue;
		}
		if (*Node1 == *Node2)
		{
			// Parts of the same physics body can't collide anyway.
			continue;
		}
		// A constraint that leaves every direction free only turns off collision between its two bodies.
		USCS_Node* Node = AddNode(UPhysicsConstraintComponent::StaticClass(), FString::Printf(TEXT("Exclude_%s_%s"), *Exclude.Body1, *Exclude.Body2), Root, FTransform::Identity);
		UPhysicsConstraintComponent* Constraint = CastChecked<UPhysicsConstraintComponent>(Node->ComponentTemplate);
		Constraint->SetLinearXLimit(LCM_Free, 0);
		Constraint->SetLinearYLimit(LCM_Free, 0);
		Constraint->SetLinearZLimit(LCM_Free, 0);
		Constraint->SetAngularTwistLimit(ACM_Free, 0);
		Constraint->SetAngularSwing1Limit(ACM_Free, 0);
		Constraint->SetAngularSwing2Limit(ACM_Free, 0);
		Constraint->ConstraintInstance.ProfileInstance.bDisableCollision = true;
		Constraint->ComponentName1.ComponentName = (*Node1)->GetVariableName();
		Constraint->ComponentName2.ComponentName = (*Node2)->GetVariableName();
	}
}

void FMjcfBlueprintBuilder::AddActuators()
{
	TArray<FMjcfImportedActuator> Actuators;
	for (int32 Index = 0; Index < Model.Actuators.Num(); ++Index)
	{
		const FMjcfActuator& Source = Model.Actuators[Index];
		const FString Name = !Source.Name.IsEmpty() ? Source.Name : FString::Printf(TEXT("Actuator%d"), Index + 1);
		const FJointInfo* Joint = Joints.Find(Source.Joint);
		if (!Joint)
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Skipped actuator \"{0}\": only actuators on a hinge or slide joint are supported", Name);
			continue;
		}
		if (Source.GainType != EMjcfActuatorGain::Fixed || Source.BiasType == EMjcfActuatorBias::Muscle || Source.BiasType == EMjcfActuatorBias::User || Source.Gear == 0)
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Skipped actuator \"{0}\": only motors, position and velocity actuators, and general actuators that work like them are supported", Name);
			continue;
		}
		if (Source.Dynamics != EMjcfActuatorDynamics::None && IsFirstReport(TEXT("ActuatorDynamics")))
		{
			UE_LOGFMT(LogScholaEditor, Warning, "Actuators such as \"{0}\" follow their control at once, because activation dynamics aren't supported (reported once)", Name);
		}

		FMjcfImportedActuator& Actuator = Actuators.AddDefaulted_GetRef();
		Actuator.Name = FName(*Name);
		Actuator.Joint = Joint->Name;
		Actuator.Gear = Source.Gear;
		Actuator.Gain = Source.GainPrm.X;
		Actuator.Bias = Source.BiasType == EMjcfActuatorBias::Affine ? Source.BiasPrm : FVector::ZeroVector;
		if (Source.DampRatio > 0 && Actuator.Bias.Y < 0)
		{
			// As in MuJoCo, the damping is this fraction of what stops the joint without overshoot, which depends on the
			// position gain and on the inertia the actuator has to move.
			const double Stiffness = -Actuator.Bias.Y;
			Actuator.Bias.Z = -Source.DampRatio * 2 * FMath::Sqrt(Stiffness * Joint->Inertia / FMath::Square(Source.Gear));
		}
		Actuator.bControlLimited = Source.bCtrlLimited;
		Actuator.ControlRange = Source.CtrlRange;
		Actuator.bForceLimited = Source.bForceLimited;
		Actuator.ForceRange = Source.ForceRange;
	}
	if (Actuators.IsEmpty())
	{
		return;
	}
	USimpleConstructionScript* ConstructionScript = Blueprint->SimpleConstructionScript;
	USCS_Node* Node = ConstructionScript->CreateNode(UMjcfActuatorComponent::StaticClass(), TEXT("Actuators"));
	CastChecked<UMjcfActuatorComponent>(Node->ComponentTemplate)->Actuators = MoveTemp(Actuators);
	ConstructionScript->AddNode(Node);
}

void FMjcfBlueprintBuilder::CheckPhysicsSettings()
{
	if (NumMovingBodies == 0)
	{
		return;
	}
	const UPhysicsSettings* Settings = UPhysicsSettings::Get();
	if (!Settings->bSubstepping)
	{
		UE_LOGFMT(LogScholaEditor, Warning,
			"Physics substepping is off, so this model's joints are only as stable as the frame rate. MuJoCo steps the model every {0} ms; for similar behavior turn on "
			"Substepping in Project Settings > Physics and lower Max Substep Delta Time",
			Model.Timestep * 1000);
	}
	const FVector Gravity = FMjcfConversion::ConvertPosition(Model.Gravity);
	const FVector ProjectGravity(0, 0, Settings->DefaultGravityZ);
	if (!Gravity.Equals(ProjectGravity, 0.01 * ProjectGravity.Size()))
	{
		UE_LOGFMT(LogScholaEditor, Warning, "The model's gravity is ({0}) m/s^2, but the project's is {1} cm/s^2 along Z. Set Default Gravity Z in Project Settings > Physics, or the level's World Settings, to match",
			Model.Gravity.ToString(), Settings->DefaultGravityZ);
	}
}

void FMjcfBlueprintBuilder::FindCollisionStandIns()
{
	CollisionStandIns.Reset();
	TMap<int32, bool> OnlyColliding;
	FindCollisionGroups(Model.WorldBody, OnlyColliding);

	// Bodies placed in the world without joints don't move, but each is a separate part: a table isn't drawn by the robot
	// beside it.
	TArray<const FMjcfBody*> PartRoots;
	for (const FMjcfBody& Child : Model.WorldBody.Bodies)
	{
		PartRoots.Add(&Child);
	}
	while (!PartRoots.IsEmpty())
	{
		const FMjcfBody* Root = PartRoots.Pop();
		TArray<const FMjcfGeom*> Geoms;
		GatherRigidPart(*Root, Geoms, PartRoots);
		const bool bDrawnByAnotherGroup = Geoms.ContainsByPredicate([&](const FMjcfGeom* Geom) { return IsShownByDefault(*Geom) && !OnlyColliding[Geom->Group]; });
		if (!bDrawnByAnotherGroup)
		{
			continue;
		}
		for (const FMjcfGeom* Geom : Geoms)
		{
			if (OnlyColliding[Geom->Group])
			{
				CollisionStandIns.Add(Geom);
			}
		}
	}
}

bool FMjcfBlueprintBuilder::IsShownByDefault(const FMjcfGeom& Geom) const
{
	// MuJoCo only draws groups 0 to 2 by default; collision-only geoms usually go in group 3.
	return Geom.Group >= 0 && Geom.Group <= 2 && FMjcfMaterialBuilder::GeomColor(Model, Geom).W > 0;
}

void FMjcfBlueprintBuilder::AddGeom(const FMjcfGeom& Geom, const FString& BodyLabel, USCS_Node& BodyNode)
{
	if (!IsShownByDefault(Geom))
	{
		return;
	}
	const FString Label = GeomLabel(Geom, BodyLabel);
	if (CollisionStandIns.Contains(&Geom))
	{
		if (IsFirstReport(TEXT("CollisionStandIns")))
		{
			UE_LOGFMT(LogScholaEditor, Display, "Geoms such as \"{0}\" collide but aren't drawn, because other geoms already draw their part (reported once)", Label);
		}
		return;
	}
	if (Geom.Type != EMjcfGeomType::Mesh && !Geom.Mesh.IsEmpty())
	{
		UE_LOGFMT(LogScholaEditor, Warning, "Skipped geom \"{0}\": a {1} fitted to mesh \"{2}\" isn't supported yet", Label, TypeName(Geom.Type), Geom.Mesh);
		return;
	}

	const FTransform Placement = ToUnreal(Geom.Position, Geom.Rotation);
	const FVector Size = Geom.Size * FMjcfConversion::CentimetersPerMeter;
	switch (Geom.Type)
	{
		case EMjcfGeomType::Mesh:
			if (UStaticMesh* const* Mesh = Meshes.Find(Geom.Mesh))
			{
				AddShape(BodyNode, Label, *Mesh, Placement, Materials.GetMaterial(Geom));
			}
			else
			{
				UE_LOGFMT(LogScholaEditor, Warning, "Skipped geom \"{0}\" because its mesh \"{1}\" wasn't imported", Label, Geom.Mesh);
			}
			break;
		case EMjcfGeomType::Sphere:
			AddFittedShape(BodyNode, Label, Sphere, FVector(Size.X), Placement, Materials.GetMaterial(Geom));
			break;
		case EMjcfGeomType::Ellipsoid:
			AddFittedShape(BodyNode, Label, Sphere, Size, Placement, Materials.GetMaterial(Geom));
			break;
		case EMjcfGeomType::Box:
			AddFittedShape(BodyNode, Label, Cube, Size, Placement, Materials.GetMaterial(Geom));
			break;
		case EMjcfGeomType::Cylinder:
			AddFittedShape(BodyNode, Label, Cylinder, FVector(Size.X, Size.X, Size.Y), Placement, Materials.GetMaterial(Geom));
			break;
		case EMjcfGeomType::Capsule:
		{
			UMaterialInterface* Material = Materials.GetMaterial(Geom);
			USCS_Node* Capsule = AddNode(USceneComponent::StaticClass(), Label, &BodyNode, Placement);
			AddFittedShape(*Capsule, Label + TEXT("_Cylinder"), Cylinder, FVector(Size.X, Size.X, Size.Y), FTransform::Identity, Material);
			AddFittedShape(*Capsule, Label + TEXT("_Top"), Sphere, FVector(Size.X), FTransform(FVector(0, 0, Size.Y)), Material);
			AddFittedShape(*Capsule, Label + TEXT("_Bottom"), Sphere, FVector(Size.X), FTransform(FVector(0, 0, -Size.Y)), Material);
			break;
		}
		case EMjcfGeomType::Plane:
			if (UStaticMesh* Plane = GetPlaneMesh(Geom, Label))
			{
				AddShape(BodyNode, Label, Plane, Placement, Materials.GetMaterial(Geom));
			}
			break;
		default:
			if (IsFirstReport(TypeName(Geom.Type)))
			{
				UE_LOGFMT(LogScholaEditor, Warning, "Skipped {0} geoms such as \"{1}\": they aren't supported yet (reported once)", TypeName(Geom.Type), Label);
			}
			break;
	}
}

USCS_Node* FMjcfBlueprintBuilder::AddNode(UClass* Class, const FString& Name, USCS_Node* ParentNode, const FTransform& Transform)
{
	USimpleConstructionScript* ConstructionScript = Blueprint->SimpleConstructionScript;
	USCS_Node* Node = ConstructionScript->CreateNode(Class, FName(*VariableName(Name)));
	USceneComponent* Template = CastChecked<USceneComponent>(Node->ComponentTemplate);
	Template->SetRelativeLocation_Direct(Transform.GetLocation());
	Template->SetRelativeRotation_Direct(Transform.Rotator());
	Template->SetRelativeScale3D_Direct(Transform.GetScale3D());
	Template->Mobility = EComponentMobility::Movable;
	if (ParentNode)
	{
		ParentNode->AddChildNode(Node);
	}
	else
	{
		ConstructionScript->AddNode(Node);
	}
	return Node;
}

void FMjcfBlueprintBuilder::AddShape(USCS_Node& ParentNode, const FString& Name, UStaticMesh* Mesh, const FTransform& Transform, UMaterialInterface* Material)
{
	USCS_Node* Node = AddNode(UStaticMeshComponent::StaticClass(), Name, &ParentNode, Transform);
	UStaticMeshComponent* Template = CastChecked<UStaticMeshComponent>(Node->ComponentTemplate);
	Template->SetStaticMesh(Mesh);
	if (Material)
	{
		for (int32 Slot = 0; Slot < Mesh->GetStaticMaterials().Num(); ++Slot)
		{
			Template->SetMaterial(Slot, Material);
		}
	}
	Template->SetCollisionProfileName(UCollisionProfile::NoCollision_ProfileName);
	Template->SetGenerateOverlapEvents(false);
	Template->SetCanEverAffectNavigation(false);
}

void FMjcfBlueprintBuilder::AddFittedShape(USCS_Node& ParentNode, const FString& Name, UStaticMesh* Shape, const FVector& HalfExtent, const FTransform& Transform,
	UMaterialInterface* Material)
{
	if (!Shape)
	{
		UE_LOGFMT(LogScholaEditor, Error, "Skipped geom \"{0}\" because the engine's basic shapes are missing", Name);
		return;
	}
	const FBox Bounds = Shape->GetBoundingBox();
	const FVector Scale = 2 * HalfExtent / Bounds.GetSize();
	const FTransform Fit(FQuat::Identity, -Bounds.GetCenter() * Scale, Scale);
	AddShape(ParentNode, Name, Shape, Fit * Transform, Material);
}

bool FMjcfBlueprintBuilder::IsFirstReport(const TCHAR* Key)
{
	bool bAlreadyReported = false;
	Reported.Add(Key, &bAlreadyReported);
	return !bAlreadyReported;
}

UStaticMesh* FMjcfBlueprintBuilder::GetPlaneMesh(const FMjcfGeom& Geom, const FString& Label)
{
	const FVector2D HalfSize(Geom.Size.X > 0 ? Geom.Size.X : InfinitePlaneHalfSize, Geom.Size.Y > 0 ? Geom.Size.Y : InfinitePlaneHalfSize);
	FVector2D UVRepeat(1, 1);
	if (const FMjcfMaterial* Material = Geom.Material.IsEmpty() ? nullptr : Model.FindMaterial(Geom.Material))
	{
		// MuJoCo repeats uniform textures TexRepeat times per two meters, as measured against its renderer.
		UVRepeat = Material->bTexUniform ? Material->TexRepeat * HalfSize : Material->TexRepeat;
	}

	const FString Key = FString::Printf(TEXT("%.9g %.9g %.9g %.9g"), HalfSize.X, HalfSize.Y, UVRepeat.X, UVRepeat.Y);
	if (UStaticMesh* const* Found = Planes.Find(Key))
	{
		return *Found;
	}
	const FString Name = MjcfAssetUtils::ClaimName(TEXT("Plane_") + MjcfAssetUtils::SanitizeName(Label), UsedNames);
	bool bCreated = false;
	UStaticMesh* Plane = MjcfMeshBuilder::SavePlane(HalfSize, UVRepeat, Folder, Name, bCreated);
	Planes.Add(Key, Plane);
	if (Plane)
	{
		Assets.Add(Plane);
	}
	return Plane;
}
