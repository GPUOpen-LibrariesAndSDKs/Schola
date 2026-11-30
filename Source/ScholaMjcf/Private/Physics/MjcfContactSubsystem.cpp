// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "Physics/MjcfContactSubsystem.h"
#include "Chaos/ContactModification.h"
#include "Chaos/ParticleHandle.h"
#include "Chaos/ShapeInstance.h"
#include "Chaos/SimCallbackObject.h"
#include "Engine/World.h"
#include "PBDRigidsSolver.h"
#include "Physics/Experimental/PhysScene_Chaos.h"
#include "Physics/PhysicsFiltering.h"

namespace
{
	class FMjcfContactCallback : public Chaos::TSimCallbackObject<Chaos::FSimCallbackNoInput, Chaos::FSimCallbackNoOutput, Chaos::ESimCallbackOptions::ContactModification>
	{
	public:
		virtual void OnPreSimulate_Internal() override {}

		virtual void OnContactModification_Internal(Chaos::FCollisionContactModifier& Modifier) override
		{
			for (Chaos::FContactPairModifier& Pair : Modifier)
			{
				const Chaos::TVec2<Chaos::FGeometryParticleHandle*> Particles = Pair.GetParticlePair();
				bool bModify = false;
				Chaos::FReal Lightest = UMjcfContactSubsystem::ReferenceMass;
				for (int32 Index = 0; Index < 2; ++Index)
				{
					const Chaos::FShapeInstance* Shape = Pair.GetShape(Index);
					bModify |= Shape && (Shape->GetSimData().Word3 & EPDF_ModifyContacts) != 0;
					// Only bodies that the contact can move count: the others have no mass as far as the contact goes.
					const Chaos::FPBDRigidParticleHandle* Rigid = Particles[Index] ? Particles[Index]->CastToRigidParticle() : nullptr;
					if (Rigid && Rigid->InvM() > 0 && (Rigid->ObjectState() == Chaos::EObjectStateType::Dynamic || Rigid->ObjectState() == Chaos::EObjectStateType::Sleeping))
					{
						Lightest = FMath::Min(Lightest, Rigid->M());
					}
				}
				if (bModify && Lightest > 0 && Lightest < UMjcfContactSubsystem::ReferenceMass)
				{
					// Chaos keeps one over the mass and one over the inertia, so heavier is a scale under 1.
					const Chaos::FReal Scale = Lightest / UMjcfContactSubsystem::ReferenceMass;
					for (int32 Index = 0; Index < 2; ++Index)
					{
						Pair.ModifyInvMassScale(Scale, Index);
						Pair.ModifyInvInertiaScale(Scale, Index);
					}
				}
			}
		}
	};
} // namespace

void UMjcfContactSubsystem::Enable()
{
	FPhysScene* Scene = GetWorld() ? GetWorld()->GetPhysicsScene() : nullptr;
	if (!Callback && Scene && Scene->GetSolver())
	{
		Callback = Scene->GetSolver()->CreateAndRegisterSimCallbackObject_External<FMjcfContactCallback>();
	}
}

void UMjcfContactSubsystem::Deinitialize()
{
	// A physics scene that is already gone has deleted the callback itself.
	FPhysScene* Scene = GetWorld() ? GetWorld()->GetPhysicsScene() : nullptr;
	if (Callback && Scene && Scene->GetSolver())
	{
		Scene->GetSolver()->UnregisterAndFreeSimCallbackObject_External(Callback);
	}
	Callback = nullptr;
	Super::Deinitialize();
}
