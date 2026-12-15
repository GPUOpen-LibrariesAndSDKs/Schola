// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "PhysicsControlComponent.h"
#include "PhysicsControlRecord.h"

namespace ScholaPhysicsControl
{
	/**
	 * Read-only access to the control records of a UPhysicsControlComponent.
	 *
	 * The engine keeps FindControlRecord protected, and offers no public way to ask which bones a control acts on.
	 * Naming the member through a derived class is the standard-conforming way to form a pointer to it, which can then
	 * be called on any UPhysicsControlComponent. Never instantiated.
	 */
	struct FPhysicsControlRecordAccess : public UPhysicsControlComponent
	{
		static const FPhysicsControlRecord* GetControlRecord(const UPhysicsControlComponent& Component, const FName Name)
		{
			using FFindControlRecord = const FPhysicsControlRecord* (UPhysicsControlComponent::*)(const FName) const;
			const FFindControlRecord Find = &FPhysicsControlRecordAccess::FindControlRecord;
			return (Component.*Find)(Name);
		}
	};
}
