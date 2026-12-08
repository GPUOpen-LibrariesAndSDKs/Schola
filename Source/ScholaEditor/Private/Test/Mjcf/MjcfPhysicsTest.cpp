// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "AssetImportTask.h"
#include "AssetToolsModule.h"
#include "Components/MjcfActuatorComponent.h"
#include "Components/MjcfBodyComponent.h"
#include "Components/MjcfJointComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Dom/JsonObject.h"
#include "Engine/Blueprint.h"
#include "Engine/DirectionalLight.h"
#include "Engine/SceneCapture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "HAL/FileManager.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ObjectTools.h"
#include "Physics/MjcfConversion.h"
#include "PhysicsEngine/PhysicsSettings.h"
#include "RenderingThread.h"
#include "Serialization/JsonSerializer.h"
#include "StaticMeshCompiler.h"
#include "Tests/AutomationCommon.h"
#include "UObject/StrongObjectPtr.h"

#if WITH_DEV_AUTOMATION_TESTS

// These tests import the models in Resources/Test/Mjcf/physics, let Unreal simulate them, and check that they move the way
// MuJoCo would move them. What MuJoCo computes for each model, such as its masses, is in the expected.json next to the
// models, under the model's file name.

namespace MjcfPhysicsTest
{
	const TCHAR* const DestinationPath = TEXT("/Game/ScholaMjcfPhysicsTest");

	/** Frames are 1/60 s, split into four physics steps each. */
	constexpr float FrameTime = 1.0f / 60.0f;
	constexpr float StepTime = 1.0f / 240.0f;

	FString GetFixtures()
	{
		return IPluginManager::Get().FindPlugin(TEXT("Schola"))->GetBaseDir() / TEXT("Resources/Test/Mjcf/physics");
	}

	/** A body as MuJoCo has it, with the bodies welded to it because they have no joint of their own. */
	struct FExpectedBody
	{
		/** In kilograms. */
		double Mass = 0;

		/** In meters, in MuJoCo's world frame. */
		FVector CenterOfMass = FVector::ZeroVector;

		/** The principal moments of inertia in kg m^2, smallest first. */
		FVector Moments = FVector::ZeroVector;
	};

	/** What MuJoCo computes for one of the models, from expected.json. */
	class FExpected
	{
	public:
		/** @param Model A file name in Resources/Test/Mjcf/physics. */
		FExpected(FAutomationTestBase& InTest, const TCHAR* Model)
			: Test(InTest)
		{
			const FString File = GetFixtures() / TEXT("expected.json");
			FString Text;
			TSharedPtr<FJsonObject> Root;
			const TSharedPtr<FJsonObject>* Models = nullptr;
			const TSharedPtr<FJsonObject>* Values = nullptr;
			const TSharedPtr<FJsonObject>* BodyValues = nullptr;
			const TSharedPtr<FJsonObject>* JointValues = nullptr;
			if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root)
				|| !Root->TryGetObjectField(TEXT("models"), Models) || !(*Models)->TryGetObjectField(Model, Values)
				|| !(*Values)->TryGetObjectField(TEXT("bodies"), BodyValues) || !(*Values)->TryGetObjectField(TEXT("joints"), JointValues))
			{
				Test.AddError(FString::Printf(TEXT("%s has nothing for %s"), *File, Model));
				return;
			}

			const auto ToVector = [](const TArray<TSharedPtr<FJsonValue>>& Numbers)
			{
				return Numbers.Num() == 3 ? FVector(Numbers[0]->AsNumber(), Numbers[1]->AsNumber(), Numbers[2]->AsNumber()) : FVector::ZeroVector;
			};
			for (const TPair<FString, TSharedPtr<FJsonValue>>& Pair : (*BodyValues)->Values)
			{
				const FJsonObject& Object = *Pair.Value->AsObject();
				FExpectedBody& Body = Bodies.Add(Pair.Key);
				Body.Mass = Object.GetNumberField(TEXT("mass"));
				Body.CenterOfMass = ToVector(Object.GetArrayField(TEXT("center_of_mass")));
				Body.Moments = ToVector(Object.GetArrayField(TEXT("moments")));
			}
			for (const TPair<FString, TSharedPtr<FJsonValue>>& Pair : (*JointValues)->Values)
			{
				Joints.Add(Pair.Key, Pair.Value->AsNumber());
			}
		}

		const FExpectedBody& GetBody(const TCHAR* Name) const
		{
			static const FExpectedBody None;
			const FExpectedBody* Body = Bodies.Find(Name);
			if (!Body)
			{
				Test.AddError(FString::Printf(TEXT("expected.json has no moving body called %s"), Name));
			}
			return Body ? *Body : None;
		}

		/** What the joint has to move with the model in its starting pose: kg m^2 for a hinge and kg for a slide. */
		double GetJointInertia(const TCHAR* Name) const
		{
			const double* Inertia = Joints.Find(Name);
			if (!Inertia)
			{
				Test.AddError(FString::Printf(TEXT("expected.json has no hinge or slide called %s"), Name));
			}
			return Inertia ? *Inertia : 0;
		}

	private:
		FAutomationTestBase& Test;
		TMap<FString, FExpectedBody> Bodies;
		TMap<FString, double> Joints;
	};

	/** Imports a model, puts it in a game world of its own, and steps the physics. Cleans everything up when it goes out of scope. */
	class FSimulation
	{
	public:
		/** @param Model The file to import: a file name in Resources/Test/Mjcf/physics, or a full path. */
		FSimulation(FAutomationTestBase& InTest, const FString& Model)
			: Test(InTest)
		{
			// Substepping is a project setting, and the importer warns when it is off.
			UPhysicsSettings* Settings = GetMutableDefault<UPhysicsSettings>();
			bSavedSubstepping = Settings->bSubstepping;
			SavedMaxSubstepDeltaTime = Settings->MaxSubstepDeltaTime;
			SavedMaxSubsteps = Settings->MaxSubsteps;
			Settings->bSubstepping = true;
			Settings->MaxSubstepDeltaTime = StepTime;
			Settings->MaxSubsteps = 8;

			TStrongObjectPtr<UAssetImportTask> Task(NewObject<UAssetImportTask>());
			Task->Filename = FPaths::IsRelative(Model) ? FPaths::ConvertRelativePathToFull(GetFixtures() / Model) : Model;
			Task->DestinationPath = DestinationPath;
			Task->bAutomated = true;
			Task->bReplaceExisting = true;
			Task->bSave = false;
			FAssetToolsModule::GetModule().Get().ImportAssetTasks({ Task.Get() });
			FStaticMeshCompilingManager::Get().FinishAllCompilation();
			Imported = Task->GetObjects();

			Blueprint = Imported.IsEmpty() ? nullptr : Cast<UBlueprint>(Imported[0]);
			if (!Test.TestNotNull(TEXT("The model is imported as a Blueprint"), Blueprint)
				|| !Test.TestTrue(TEXT("A game world is created"), World.CreateTestWorld(EWorldType::Game) && World.BeginPlayInTestWorld()))
			{
				return;
			}
			Actor = World.GetTestWorld()->SpawnActor<AActor>(Blueprint->GeneratedClass, FTransform::Identity);
			Test.TestNotNull(TEXT("The Blueprint is spawned"), Actor);
		}

		~FSimulation()
		{
			if (World.GetTestWorld())
			{
				World.DestroyTestWorld(true);
			}
			ObjectTools::ForceDeleteObjects(Imported, false);

			UPhysicsSettings* Settings = GetMutableDefault<UPhysicsSettings>();
			Settings->bSubstepping = bSavedSubstepping;
			Settings->MaxSubstepDeltaTime = SavedMaxSubstepDeltaTime;
			Settings->MaxSubsteps = SavedMaxSubsteps;
		}

		bool IsValid() const { return Actor != nullptr; }

		/** Steps the world for Seconds, calling EachFrame after every frame. */
		void Run(double Seconds, TFunctionRef<void()> EachFrame = [] {})
		{
			for (int32 Frame = 0; Frame < FMath::RoundToInt32(Seconds / FrameTime); ++Frame)
			{
				World.TickTestWorld(FrameTime);
				Time += FrameTime;
				EachFrame();
			}
		}

		/** Seconds simulated so far. */
		double GetTime() const { return Time; }

		/** How fast things fall in this world, in m/s². */
		double GetGravity() const { return -World.GetTestWorld()->GetGravityZ() / FMjcfConversion::CentimetersPerMeter; }

		UMjcfBodyComponent* GetBody(const TCHAR* Name) const
		{
			TInlineComponentArray<UMjcfBodyComponent*> Bodies(Actor);
			UMjcfBodyComponent** Body = Bodies.FindByPredicate([Name](const UMjcfBodyComponent* Candidate) { return Candidate->BodyName == Name; });
			if (!Body)
			{
				Test.AddError(FString::Printf(TEXT("The model has no body called %s"), Name));
				return nullptr;
			}
			return *Body;
		}

		/** Returns where a point given in MuJoCo's units in a body's frame is now, in MuJoCo's world frame. */
		FVector GetPoint(const TCHAR* Body, const FVector& Point = FVector::ZeroVector) const
		{
			const UMjcfBodyComponent* Component = GetBody(Body);
			if (!Component)
			{
				return FVector::ZeroVector;
			}
			// Converting from Unreal back to MuJoCo is the same mirroring, with meters per centimeter instead.
			const FVector InUnreal = Component->GetComponentTransform().TransformPosition(FMjcfConversion::ConvertPosition(Point));
			return FMjcfConversion::ConvertPosition(InUnreal) / FMath::Square(FMjcfConversion::CentimetersPerMeter);
		}

		/** Finds the constraint that has the MuJoCo joint called Name. */
		UMjcfJointComponent* GetJointComponent(const TCHAR* Name, int32* OutIndex = nullptr) const
		{
			TInlineComponentArray<UMjcfJointComponent*> Constraints(Actor);
			for (UMjcfJointComponent* Constraint : Constraints)
			{
				const int32 Index = Constraint->FindJoint(Name);
				if (Index != INDEX_NONE)
				{
					if (OutIndex)
					{
						*OutIndex = Index;
					}
					return Constraint;
				}
			}
			Test.AddError(FString::Printf(TEXT("The model has no joint called %s"), Name));
			return nullptr;
		}

		const FMjcfImportedJoint* GetJoint(const TCHAR* Name) const
		{
			int32 Index = INDEX_NONE;
			const UMjcfJointComponent* Constraint = GetJointComponent(Name, &Index);
			return Constraint ? &Constraint->Joints[Index] : nullptr;
		}

		double GetPosition(const TCHAR* Joint) const
		{
			const UMjcfJointComponent* Constraint = GetJointComponent(Joint);
			return Constraint ? Constraint->GetJointPosition(Joint) : 0;
		}

		double GetVelocity(const TCHAR* Joint) const
		{
			const UMjcfJointComponent* Constraint = GetJointComponent(Joint);
			return Constraint ? Constraint->GetJointVelocity(Joint) : 0;
		}

		void SetControl(const TCHAR* Actuator, double Value) const
		{
			if (UMjcfActuatorComponent* Actuators = GetActuators())
			{
				Actuators->SetControl(Actuator, Value);
			}
		}

		UMjcfActuatorComponent* GetActuators() const
		{
			UMjcfActuatorComponent* Actuators = Actor->FindComponentByClass<UMjcfActuatorComponent>();
			Test.TestNotNull(TEXT("The model has an actuator component"), Actuators);
			return Actuators;
		}

		AActor* GetActor() const { return Actor; }

	private:
		FAutomationTestBase& Test;
		FTestWorldWrapper World;
		TArray<UObject*> Imported;
		UBlueprint* Blueprint = nullptr;
		AActor* Actor = nullptr;
		double Time = 0;
		bool bSavedSubstepping = false;
		float SavedMaxSubstepDeltaTime = 0;
		int32 SavedMaxSubsteps = 0;
	};

	constexpr EAutomationTestFlags Flags = EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter;
} // namespace MjcfPhysicsTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsBodiesTest, "Schola.Mjcf.Physics.Bodies", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsBodiesTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	AddExpectedMessage(TEXT("cylinder geoms such as"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1, false);
	AddExpectedMessage(TEXT("ellipsoid geoms such as"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1, false);
	FSimulation Simulation(*this, TEXT("bodies.xml"));
	if (!Simulation.IsValid())
	{
		return false;
	}
	UMjcfBodyComponent* Box = Simulation.GetBody(TEXT("box"));
	UMjcfBodyComponent* Shelf = Simulation.GetBody(TEXT("shelf"));
	UMjcfBodyComponent* Compound = Simulation.GetBody(TEXT("compound"));
	UMjcfBodyComponent* Welded = Simulation.GetBody(TEXT("welded"));
	if (!Box || !Shelf || !Compound || !Welded)
	{
		return false;
	}

	TestTrue(TEXT("Bodies with a joint are simulated"), Box->IsSimulatingPhysics() && Compound->IsSimulatingPhysics());
	TestFalse(TEXT("Bodies without a joint under the world are not"), Shelf->IsSimulatingPhysics());
	TestFalse(TEXT("A body without a joint has no physics body of its own"), Welded->BodyInstance.IsValidBodyInstance());

	// "compound" includes "welded", which has no joint and so moves with it.
	const FExpected MuJoCo(*this, TEXT("bodies.xml"));
	const FExpectedBody& ExpectedCompound = MuJoCo.GetBody(TEXT("compound"));
	const FVector CompoundCenter = FMjcfConversion::ConvertPosition(ExpectedCompound.CenterOfMass);
	TestEqual(TEXT("Mass from a geom's density"), Box->BodyInstance.GetBodyMass(), float(MuJoCo.GetBody(TEXT("box")).Mass), 1e-4f);
	TestEqual(TEXT("Mass of a body and its jointless child"), Compound->BodyInstance.GetBodyMass(), float(ExpectedCompound.Mass), 1e-4f);
	TestEqual(TEXT("Center of mass"), Compound->BodyInstance.GetCOMPosition(), CompoundCenter, 0.01f);
	TArray<double> Moments = { Compound->BodyInstance.GetBodyInertiaTensor().X, Compound->BodyInstance.GetBodyInertiaTensor().Y, Compound->BodyInstance.GetBodyInertiaTensor().Z };
	Moments.Sort();
	TestEqual(TEXT("Smallest moment of inertia"), Moments[0], FMjcfConversion::ConvertInertia(ExpectedCompound.Moments.X), 1.0);
	TestEqual(TEXT("Middle moment of inertia"), Moments[1], FMjcfConversion::ConvertInertia(ExpectedCompound.Moments.Y), 1.0);
	TestEqual(TEXT("Largest moment of inertia"), Moments[2], FMjcfConversion::ConvertInertia(ExpectedCompound.Moments.Z), 1.0);

	// Unreal works the mass out from the shapes again when, for example, the physical material changes.
	const FVector InertiaBefore = Compound->BodyInstance.GetBodyInertiaTensor();
	Compound->BodyInstance.UpdateMassProperties();
	TestEqual(TEXT("Mass after Unreal recomputes it"), Compound->BodyInstance.GetBodyMass(), float(ExpectedCompound.Mass), 1e-4f);
	TestEqual(TEXT("Center of mass after Unreal recomputes it"), Compound->BodyInstance.GetCOMPosition(), CompoundCenter, 0.01f);
	TestEqual(TEXT("Inertia after Unreal recomputes it"), Compound->BodyInstance.GetBodyInertiaTensor(), InertiaBefore, 1.0f);

	const FVector WeldedBefore = Welded->GetRelativeLocation();
	Simulation.Run(3.0);

	// It may slide a little as it lands.
	const FVector BoxCenter = Simulation.GetPoint(TEXT("box"));
	TestEqual(TEXT("The box rests on the floor with its center half its height up"), BoxCenter.Z, 0.1, 0.002);
	TestTrue(FString::Printf(TEXT("The box lands where it was dropped (%.1f mm away)"), BoxCenter.Size2D() * 1000), BoxCenter.Size2D() < 0.03);
	TestEqual(TEXT("The marble rests on the shelf"), Simulation.GetPoint(TEXT("marble")), FVector(-1, 0, 0.6), 0.005);
	TestEqual(TEXT("The shelf stays where it is"), Simulation.GetPoint(TEXT("shelf")), FVector(-1, 0, 0.5), 1e-6);
	// Imported bodies never sleep, so the box has to come to rest by itself.
	const double BoxSpeed = Box->GetPhysicsLinearVelocity().Size() / FMjcfConversion::CentimetersPerMeter;
	const double BoxTurning = Box->GetPhysicsAngularVelocityInDegrees().Size();
	TestTrue(TEXT("A body at rest stays awake"), Box->RigidBodyIsAwake());
	TestTrue(FString::Printf(TEXT("and still (it moves at %.3f mm/s and turns at %.3f deg/s)"), BoxSpeed * 1000, BoxTurning), BoxSpeed < 0.001 && BoxTurning < 0.1);
	const double CompoundHeight = Simulation.GetPoint(TEXT("compound")).Z;
	TestTrue(FString::Printf(TEXT("The compound body lands on the floor (its origin is %.3f m up)"), CompoundHeight), CompoundHeight > 0 && CompoundHeight < 0.45);
	TestEqual(TEXT("The jointless child moves with its parent"), Welded->GetRelativeLocation(), WeldedBefore, 1e-6f);
	TestTrue(TEXT("The jointless child is still attached"), Welded->GetAttachParent() == Compound);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsRestingTest, "Schola.Mjcf.Physics.Resting", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsRestingTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("resting.xml"));
	const TCHAR* const Boxes[] = { TEXT("gentle_light"), TEXT("gentle_heavy"), TEXT("steep_light"), TEXT("steep_heavy") };
	FVector Starts[UE_ARRAY_COUNT(Boxes)];
	for (int32 Box = 0; Box < UE_ARRAY_COUNT(Boxes); ++Box)
	{
		if (!Simulation.IsValid() || !Simulation.GetBody(Boxes[Box]))
		{
			return false;
		}
		Starts[Box] = Simulation.GetPoint(Boxes[Box]);
	}
	const auto GetMoved = [&](int32 Box) { return FVector::Dist(Simulation.GetPoint(Boxes[Box]), Starts[Box]); };

	// Chaos by itself gives the 5 g boxes no friction (see UMjcfContactSubsystem), and the one on the steep slope would
	// slide 0.94 m in this time. With Unreal's default friction of 0.7, both slide 0.39 m.
	Simulation.Run(0.5);
	const double Light = GetMoved(2);
	const double Heavy = GetMoved(3);
	TestTrue(FString::Printf(TEXT("A box slides down a slope too steep for friction to hold it (it slid %.3f m)"), Heavy), Heavy > 0.2);
	TestTrue(FString::Printf(TEXT("A light box slides as far as a heavy one (%.3f m against %.3f m)"), Light, Heavy), FMath::Abs(Light - Heavy) < 0.02 * Heavy);

	Simulation.Run(2.5);
	TestTrue(FString::Printf(TEXT("Friction holds a heavy box on a gentle slope (it moved %.2f mm)"), GetMoved(1) * 1000), GetMoved(1) < 0.001);
	TestTrue(FString::Printf(TEXT("and a light one (it moved %.2f mm)"), GetMoved(0) * 1000), GetMoved(0) < 0.001);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsArmatureTest, "Schola.Mjcf.Physics.Armature", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsArmatureTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("armature.xml"));
	const UMjcfBodyComponent* Body = Simulation.IsValid() ? Simulation.GetBody(TEXT("rotor")) : nullptr;
	if (!Body)
	{
		return false;
	}

	// The armature is added about the hinge axis only, so only the moment along Z (the largest, 0.3) grows, to 0.31.
	const FVector Tensor = Body->BodyInstance.GetBodyInertiaTensor();
	TArray<double> Moments = { Tensor.X, Tensor.Y, Tensor.Z };
	Moments.Sort();
	TestEqual(TEXT("Smallest moment of inertia is unchanged"), Moments[0], FMjcfConversion::ConvertInertia(0.1), 1.0);
	TestEqual(TEXT("Middle moment of inertia is unchanged"), Moments[1], FMjcfConversion::ConvertInertia(0.2), 1.0);
	TestEqual(TEXT("The moment about the hinge includes the armature"), Moments[2], FMjcfConversion::ConvertInertia(0.31), 1.0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsPendulumTest, "Schola.Mjcf.Physics.Pendulum", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsPendulumTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("pendulum.xml"));
	const FMjcfImportedJoint* Joint = Simulation.IsValid() ? Simulation.GetJoint(TEXT("swing")) : nullptr;
	if (!Joint)
	{
		return false;
	}
	const double Inertia = FExpected(*this, TEXT("pendulum.xml")).GetJointInertia(TEXT("swing"));
	TestEqual(TEXT("Inertia about the hinge"), Joint->Inertia, Inertia, 1e-6);
	TestEqual(TEXT("The joint starts at 0"), Simulation.GetPosition(TEXT("swing")), 0.0, 1e-6);

	// The pendulum starts turned 0.1 rad about +Y from hanging straight down, which puts the bob at negative X. Swinging down
	// turns it back, so the joint angle falls and the bob moves toward positive X.
	const double StartX = Simulation.GetPoint(TEXT("pendulum"), FVector(0, 0, -0.5)).X;
	TestEqual(TEXT("The bob starts on the negative X side"), StartX, -0.5 * FMath::Sin(0.1), 1e-6);
	Simulation.Run(0.25);
	TestTrue(TEXT("The joint angle falls as the pendulum swings down"), Simulation.GetPosition(TEXT("swing")) < -0.02);
	TestTrue(TEXT("The joint velocity is negative on the way down"), Simulation.GetVelocity(TEXT("swing")) < -0.05);
	TestTrue(TEXT("The bob moves toward positive X"), Simulation.GetPoint(TEXT("pendulum"), FVector(0, 0, -0.5)).X > StartX + 0.01);

	// Time the swings by when the pendulum passes straight down, which is at -0.1 rad, on its way back.
	TArray<double> Crossings;
	double LowestAngle = 0;
	double PreviousAngle = Simulation.GetPosition(TEXT("swing")) + 0.1;
	Simulation.Run(10.0, [&]()
	{
		const double Angle = Simulation.GetPosition(TEXT("swing")) + 0.1;
		if (PreviousAngle < 0 && Angle >= 0)
		{
			Crossings.Add(Simulation.GetTime() - FrameTime * Angle / (Angle - PreviousAngle));
		}
		LowestAngle = FMath::Min(LowestAngle, Angle - 0.1);
		PreviousAngle = Angle;
	});
	if (!TestTrue(TEXT("The pendulum keeps swinging"), Crossings.Num() >= 5))
	{
		return false;
	}
	// A pendulum's period is 2 pi sqrt(inertia / (mass * gravity * distance)), and 0.06% longer for a 0.1 rad swing.
	const double Expected = UE_DOUBLE_TWO_PI * FMath::Sqrt(Inertia / (1.0 * Simulation.GetGravity() * 0.5)) * (1 + 0.1 * 0.1 / 16);
	const double Period = (Crossings.Last() - Crossings[0]) / (Crossings.Num() - 1);
	TestTrue(FString::Printf(TEXT("The period is within 2%% of %.4f s (got %.4f s)"), Expected, Period), FMath::Abs(Period - Expected) < 0.02 * Expected);
	TestTrue(FString::Printf(TEXT("It swings as far past the bottom as it started from, to -0.2 rad (got %.4f)"), LowestAngle), FMath::Abs(LowestAngle + 0.2) < 0.01);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsHingeLimitsTest, "Schola.Mjcf.Physics.HingeLimits", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsHingeLimitsTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("hinge_limits.xml"));
	if (!Simulation.IsValid() || !Simulation.GetJoint(TEXT("elbow")))
	{
		return false;
	}
	TestEqual(TEXT("The joint starts at 0, although its range is centered on 0.35"), Simulation.GetPosition(TEXT("elbow")), 0.0, 1e-4);

	// A motor holds its joint until it gets its first control. With no torque from the motor, gravity turns the arm down.
	Simulation.SetControl(TEXT("push"), 0);
	Simulation.Run(3.0);
	TestEqual(TEXT("Gravity turns the arm to the upper end of its range"), Simulation.GetPosition(TEXT("elbow")), 1.0, 0.02);

	// Gravity turns the arm with at most 2 N m, so 20 N m the other way pushes it up to the other limit.
	Simulation.SetControl(TEXT("push"), -20);
	Simulation.Run(3.0);
	TestEqual(TEXT("The motor pushes the arm to the lower end of its range"), Simulation.GetPosition(TEXT("elbow")), -0.3, 0.02);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsSlideAndBallTest, "Schola.Mjcf.Physics.SlideAndBall", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsSlideAndBallTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("slide_and_ball.xml"));
	const UMjcfBodyComponent* Slider = Simulation.IsValid() ? Simulation.GetBody(TEXT("slider")) : nullptr;
	if (!Slider || !Simulation.GetJoint(TEXT("rail")) || !Simulation.GetJoint(TEXT("socket")))
	{
		return false;
	}

	const FVector Rail = FVector(1, 0, -1).GetSafeNormal();
	const FVector SliderStart(0, 0, 1);
	const FVector Socket(1, 0, 1);
	const FVector BobOffset(0.2, 0.1, -0.3);
	const FQuat SliderRotation = Slider->GetComponentQuat();
	double MaxOffRail = 0;
	double MaxTurn = 0;
	double MaxSocketGap = 0;
	FBox BobReach(ForceInit);
	Simulation.Run(4.0, [&]()
	{
		const FVector Moved = Simulation.GetPoint(TEXT("slider")) - SliderStart;
		MaxOffRail = FMath::Max(MaxOffRail, (Moved - FVector::DotProduct(Moved, Rail) * Rail).Size());
		MaxTurn = FMath::Max(MaxTurn, SliderRotation.AngularDistance(Slider->GetComponentQuat()));
		MaxSocketGap = FMath::Max(MaxSocketGap, FVector::Dist(Simulation.GetPoint(TEXT("hanging")), Socket));
		BobReach += Simulation.GetPoint(TEXT("hanging"), BobOffset) - Socket;
	});

	TestEqual(TEXT("The slider stops at the end of its range"), Simulation.GetPosition(TEXT("rail")), 0.3, 0.005);
	TestEqual(TEXT("That is 0.3 m down the rail"), Simulation.GetPoint(TEXT("slider")), SliderStart + 0.3 * Rail, 0.005);
	TestTrue(FString::Printf(TEXT("The slider stays on the rail (strayed %.2f mm)"), MaxOffRail * 1000), MaxOffRail < 0.002);
	TestTrue(FString::Printf(TEXT("The slider doesn't turn (turned %.3f rad)"), MaxTurn), MaxTurn < 0.01);

	TestTrue(FString::Printf(TEXT("The ball joint stays together (came %.2f mm apart)"), MaxSocketGap * 1000), MaxSocketGap < 0.002);
	TestTrue(TEXT("The hanging body swings through to the other side in X"), BobReach.Min.X < -0.1 && BobReach.Max.X > 0.19);
	TestTrue(TEXT("and in Y, so it turns about more than one axis"), BobReach.Min.Y < -0.05 && BobReach.Max.Y > 0.09);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsMultiHingeTest, "Schola.Mjcf.Physics.MultiHinge", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsMultiHingeTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("multi_hinge.xml"));
	if (!Simulation.IsValid() || !Simulation.GetJoint(TEXT("gimbal_x")) || !Simulation.GetJoint(TEXT("tilt")))
	{
		return false;
	}

	// The gimbal's joint positions, put through MuJoCo's hinges in order, should put the weight where it is, and its joint
	// velocities should be how fast those positions change.
	const TCHAR* const Gimbal[] = { TEXT("gimbal_x"), TEXT("gimbal_y"), TEXT("gimbal_z") };
	const FVector Pivot(0, 0, 1);
	const FVector Weight(0.08, 0.05, -0.2);
	double Previous[3] = {};
	double PreviousVelocity[3] = {};
	double MaxPlaceError = 0;
	double MaxVelocityError = 0;
	double MaxAngle[3] = {};
	bool bFirstFrame = true;
	Simulation.Run(3.0, [&]()
	{
		double Position[3];
		double Velocity[3];
		for (int32 Joint = 0; Joint < 3; ++Joint)
		{
			Position[Joint] = Simulation.GetPosition(Gimbal[Joint]);
			Velocity[Joint] = Simulation.GetVelocity(Gimbal[Joint]);
			MaxAngle[Joint] = FMath::Max(MaxAngle[Joint], FMath::Abs(Position[Joint]));
			if (!bFirstFrame)
			{
				const double Change = FMath::UnwindRadians(Position[Joint] - Previous[Joint]) / FrameTime;
				MaxVelocityError = FMath::Max(MaxVelocityError, FMath::Abs(Change - (Velocity[Joint] + PreviousVelocity[Joint]) / 2));
			}
			Previous[Joint] = Position[Joint];
			PreviousVelocity[Joint] = Velocity[Joint];
		}
		bFirstFrame = false;
		const FQuat Hinges = FQuat(FVector::XAxisVector, Position[0]) * FQuat(FVector::YAxisVector, Position[1]) * FQuat(FVector::ZAxisVector, Position[2]);
		MaxPlaceError = FMath::Max(MaxPlaceError, FVector::Dist(Simulation.GetPoint(TEXT("gimbal"), Weight), Pivot + Hinges.RotateVector(Weight)));
	});
	TestTrue(FString::Printf(TEXT("The gimbal swings about X and Y (by up to %.2f and %.2f rad)"), MaxAngle[0], MaxAngle[1]), MaxAngle[0] > 0.2 && MaxAngle[1] > 0.3);
	TestTrue(FString::Printf(TEXT("Its joint positions put the weight where it is (%.2f mm off at most)"), MaxPlaceError * 1000), MaxPlaceError < 0.003);
	TestTrue(FString::Printf(TEXT("Its joint velocities are how fast the positions change (%.3f rad/s off at most)"), MaxVelocityError), MaxVelocityError < 0.1);

	// The servo turns the turret 1 rad about X, which turns the pan hinge's axis away from the world's Y axis. The motor's
	// torque should turn the ball about that axis: 0.002 N m speeds up its 0.004 kg m^2 by 0.5 rad/s every second.
	Simulation.SetControl(TEXT("tilt_servo"), 1.0);
	Simulation.Run(2.0);
	TestEqual(TEXT("The servo tilts the turret"), Simulation.GetPosition(TEXT("tilt")), 1.0, 0.02);
	TestEqual(TEXT("while the motor holds the pan hinge until its first control"), Simulation.GetPosition(TEXT("pan")), 0.0, 0.02);
	Simulation.SetControl(TEXT("pan_motor"), 0.002);
	Simulation.Run(1.0);
	TestEqual(TEXT("The motor turns the pan hinge about its tilted axis"), Simulation.GetVelocity(TEXT("pan")), 0.5, 0.05);
	TestEqual(TEXT("and doesn't turn the tilt hinge"), Simulation.GetPosition(TEXT("tilt")), 1.0, 0.03);
	TestEqual(TEXT("which stays still"), Simulation.GetVelocity(TEXT("tilt")), 0.0, 0.05);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsSpringAndFrictionTest, "Schola.Mjcf.Physics.SpringAndFriction", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsSpringAndFrictionTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("spring_and_friction.xml"));
	if (!Simulation.IsValid() || !Simulation.GetJoint(TEXT("spring")) || !Simulation.GetJoint(TEXT("tight")) || !Simulation.GetJoint(TEXT("loose")))
	{
		return false;
	}
	Simulation.Run(5.0);

	// The spring pushes with 200 N/m * (0.1 m - position), and the weight pulls down with 2 kg * gravity.
	const double Rest = 0.1 - 2 * Simulation.GetGravity() / 200;
	TestEqual(TEXT("The weight settles where the spring carries it"), Simulation.GetPosition(TEXT("spring")), Rest, 0.002);
	TestEqual(TEXT("and stops there"), Simulation.GetVelocity(TEXT("spring")), 0.0, 0.01);

	// Unreal's friction lets the arm creep, here at less than a thousandth of a radian per second.
	TestEqual(TEXT("Dry friction stronger than gravity's torque holds the arm"), Simulation.GetPosition(TEXT("tight")), 0.0, 0.005);
	// Friction of 1 N m can only hold the arm once gravity's torque, 1.96 N m * cos(angle), is below that: past 1.04 rad.
	const double Loose = Simulation.GetPosition(TEXT("loose"));
	TestTrue(FString::Printf(TEXT("Weaker dry friction lets the arm fall until it can hold it (stopped at %.3f rad)"), Loose), Loose > 1.0 && Loose < 2.1);
	TestEqual(TEXT("and then it stays there"), Simulation.GetVelocity(TEXT("loose")), 0.0, 0.02);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsChainTest, "Schola.Mjcf.Physics.Chain", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsChainTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	FSimulation Simulation(*this, TEXT("chain.xml"));
	const FMjcfImportedJoint* First = Simulation.IsValid() ? Simulation.GetJoint(TEXT("hinge1")) : nullptr;
	if (!First)
	{
		return false;
	}
	const FExpected MuJoCo(*this, TEXT("chain.xml"));
	TestEqual(TEXT("The first hinge moves the whole chain"), First->Inertia, MuJoCo.GetJointInertia(TEXT("hinge1")), 1e-6);
	TestEqual(TEXT("The last hinge moves one link"), Simulation.GetJoint(TEXT("hinge5"))->Inertia, MuJoCo.GetJointInertia(TEXT("hinge5")), 1e-6);

	// Each link's hinge is at its origin, which should stay at the far end of the link before it, 0.2 m along.
	const TCHAR* const Links[] = { TEXT("link1"), TEXT("link2"), TEXT("link3"), TEXT("link4"), TEXT("link5") };
	// The chain starts out level, 2 m up, and nothing pushes it, so its tip can never get higher than that.
	double MaxGap = 0;
	double LowestTip = 2;
	double HighestTip = 2;
	Simulation.Run(60.0, [&]()
	{
		MaxGap = FMath::Max(MaxGap, FVector::Dist(Simulation.GetPoint(Links[0]), FVector(0, 0, 2)));
		for (int32 Link = 1; Link < UE_ARRAY_COUNT(Links); ++Link)
		{
			MaxGap = FMath::Max(MaxGap, FVector::Dist(Simulation.GetPoint(Links[Link]), Simulation.GetPoint(Links[Link - 1], FVector(0.2, 0, 0))));
		}
		const double Tip = Simulation.GetPoint(Links[4], FVector(0.2, 0, 0)).Z;
		LowestTip = FMath::Min(LowestTip, Tip);
		HighestTip = FMath::Max(HighestTip, Tip);
	});
	TestTrue(FString::Printf(TEXT("The links stay connected for a minute (came %.2f mm apart)"), MaxGap * 1000), MaxGap < 0.005);
	TestTrue(FString::Printf(TEXT("The chain swings all the way down (its tip reached %.3f m)"), LowestTip), LowestTip < 1.05);
	TestTrue(FString::Printf(TEXT("The chain doesn't gain energy (its tip reached %.3f m)"), HighestTip), HighestTip < 2.01);
	// The hinges' damping has taken most of the swing out of it by now.
	const FVector End = Simulation.GetPoint(Links[4], FVector(0.2, 0, 0));
	TestTrue(FString::Printf(TEXT("It ends hanging near straight down (its tip is at %s)"), *End.ToString()), FMath::Abs(End.X) < 0.2 && FMath::Abs(End.Y) < 0.001 && End.Z < 1.05);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsActuatorsTest, "Schola.Mjcf.Physics.Actuators", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsActuatorsTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	AddExpectedMessage(TEXT("cylinder geoms such as"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1, false);
	AddExpectedMessage(TEXT("has no actuator called \"missing\""), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1, false);
	FSimulation Simulation(*this, TEXT("actuators.xml"));
	UMjcfActuatorComponent* Actuators = Simulation.IsValid() ? Simulation.GetActuators() : nullptr;
	if (!Actuators)
	{
		return false;
	}
	TestEqual(TEXT("Every actuator is imported, in order"), FString::JoinBy(Actuators->GetActuatorNames(), TEXT(","), [](FName Name) { return Name.ToString(); }),
		FString(TEXT("hold,servo,lift,spin,torque,raise")));

	// Nothing has been given a control yet. Gravity turns each arm with about 2 N m, and each actuator holds its arm where it
	// started: the position actuators because their control starts at that angle, and the motor with a controller of its own.
	Simulation.Run(1.0);
	TestEqual(TEXT("A position actuator holds its arm at the start"), Simulation.GetPosition(TEXT("shoulder")), 0.0, 0.02);
	TestEqual(TEXT("So does one written as a general actuator"), Simulation.GetPosition(TEXT("servo_joint")), 0.0, 0.02);
	TestEqual(TEXT("A motor holds its arm until its first control"), Simulation.GetPosition(TEXT("pivot")), 0.0, 0.03);
	TestEqual(TEXT("A velocity actuator keeps its wheel still"), Simulation.GetVelocity(TEXT("axle")), 0.0, 0.01);
	TestEqual(TEXT("A motor on a slide joint holds its weight up"), Simulation.GetPosition(TEXT("shaft")), 0.0, 0.01);

	// The position actuators' torque is 200 N m/rad * (control - angle), so gravity leaves them 0.01 rad short of 0.5.
	Simulation.SetControl(TEXT("hold"), 0.5);
	Simulation.SetControl(TEXT("servo"), 0.5);
	Simulation.SetControl(TEXT("lift"), 0);
	Simulation.SetControl(TEXT("spin"), 2);
	Simulation.Run(2.0);
	TestEqual(TEXT("The position actuator moves its arm to the angle asked for"), Simulation.GetPosition(TEXT("shoulder")), 0.5, 0.02);
	TestEqual(TEXT("and holds it there against gravity"), Simulation.GetVelocity(TEXT("shoulder")), 0.0, 0.02);
	TestEqual(TEXT("The general actuator does the same"), Simulation.GetPosition(TEXT("servo_joint")), 0.5, 0.02);
	TestTrue(TEXT("A motor with a control of 0 lets its arm fall"), Simulation.GetPosition(TEXT("pivot")) > 0.5);
	TestEqual(TEXT("The velocity actuator turns its wheel at the speed asked for"), Simulation.GetVelocity(TEXT("axle")), 2.0, 0.04);

	// A motor's torque is its gear times its control: 5 * 0.02 = 0.1 N m, which speeds up 0.01 kg m^2 by 10 rad/s every second.
	// On a slide joint it is a force. Twice the 1 kg weight's weight makes it fall upward.
	Simulation.SetControl(TEXT("torque"), 0.02);
	Simulation.SetControl(TEXT("raise"), 2 * Simulation.GetGravity());
	Simulation.Run(1.0);
	TestEqual(TEXT("The motor's torque is its gear times its control"), Simulation.GetVelocity(TEXT("spindle")), 10.0, 0.1);
	TestEqual(TEXT("A motor on a slide joint pushes along the joint"), Simulation.GetVelocity(TEXT("shaft")), Simulation.GetGravity(), 0.1);
	Simulation.SetControl(TEXT("torque"), -0.02);
	Simulation.Run(0.5);
	TestEqual(TEXT("A negative control pushes the other way, which slows the wheel down again"), Simulation.GetVelocity(TEXT("spindle")), 5.0, 0.1);

	Simulation.SetControl(TEXT("torque"), 3);
	TestEqual(TEXT("Controls are limited to the control range"), Actuators->GetControl(TEXT("torque")), 1.0);
	Simulation.SetControl(TEXT("missing"), 1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsWideHingeTest, "Schola.Mjcf.Physics.WideHinge", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsWideHingeTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;
	FSimulation Simulation(*this, TEXT("wide_hinge.xml"));
	if (!Simulation.IsValid() || !Simulation.GetJoint(TEXT("axle")))
	{
		return false;
	}

	// Each in-range endpoint is more than half a turn from the other. The shorter quaternion path runs through the stop.
	Simulation.SetControl(TEXT("servo"), -1.6);
	Simulation.Run(1.0);
	TestEqual(TEXT("The servo reaches the lower end of the range"), Simulation.GetPosition(TEXT("axle")), -1.6, 0.02);
	Simulation.SetControl(TEXT("servo"), 2.3);
	Simulation.Run(1.0);
	TestEqual(TEXT("The servo crosses the wide range in the positive direction"), Simulation.GetPosition(TEXT("axle")), 2.3, 0.02);
	Simulation.SetControl(TEXT("servo"), -1.6);
	Simulation.Run(1.0);
	TestEqual(TEXT("The servo crosses the wide range in the negative direction"), Simulation.GetPosition(TEXT("axle")), -1.6, 0.02);
	return true;
}

/** A test of a model the test doesn't know: the importer's warnings about it are reported without failing the test. */
class FMjcfAnyModelTest : public FAutomationTestBase
{
public:
	using FAutomationTestBase::FAutomationTestBase;
	virtual bool ElevateLogWarningsToErrors() override { return false; }
};

// Optional trajectory capture for the external MuJoCo comparison runner.
IMPLEMENT_CUSTOM_SIMPLE_AUTOMATION_TEST(FMjcfTrajectoryCaptureTest, FMjcfAnyModelTest, "Schola.Mjcf.Benchmark.Capture", MjcfPhysicsTest::Flags)
bool FMjcfTrajectoryCaptureTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;
	const FString Manifest = FPlatformMisc::GetEnvironmentVariable(TEXT("SCHOLA_MJCF_BENCHMARK_MANIFEST"));
	if (Manifest.IsEmpty())
	{
		AddInfo(TEXT("Set SCHOLA_MJCF_BENCHMARK_MANIFEST to capture trajectories"));
		return true;
	}
	FString Text;
	TSharedPtr<FJsonObject> Root;
	if (!FFileHelper::LoadFileToString(Text, *Manifest)
		|| !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		AddError(FString::Printf(TEXT("Could not read benchmark manifest %s"), *Manifest));
		return false;
	}
	const TArray<TSharedPtr<FJsonValue>>* Cases = nullptr;
	FString Output;
	if (!Root->TryGetArrayField(TEXT("cases"), Cases) || Cases->IsEmpty()
		|| !Root->TryGetStringField(TEXT("output"), Output) || Output.IsEmpty())
	{
		AddError(TEXT("Benchmark manifest needs cases and an output path"));
		return false;
	}

	const auto Quote = [](const FString& Value) { return TEXT("\"") + Value.Replace(TEXT("\""), TEXT("\"\"")) + TEXT("\""); };
	FString Csv = TEXT("case,frame,gravity_z,kind,name,channel,unit,value\n");
	FString PoseOutput;
	const bool bCapturePoses = Root->TryGetStringField(TEXT("pose_output"), PoseOutput) && !PoseOutput.IsEmpty();
	FString Poses = TEXT("case,frame,name,x,y,z,qw,qx,qy,qz\n");
	bool bFinite = true;
	for (const TSharedPtr<FJsonValue>& Item : *Cases)
	{
		const TSharedPtr<FJsonObject>* Case = nullptr;
		const TArray<TSharedPtr<FJsonValue>>* Commands = nullptr;
		FString Name, Model;
		int32 Frames = 0;
		if (!Item->TryGetObject(Case) || !(*Case)->TryGetStringField(TEXT("name"), Name)
			|| !(*Case)->TryGetStringField(TEXT("model"), Model) || FPaths::IsRelative(Model)
			|| !(*Case)->TryGetNumberField(TEXT("frames"), Frames) || Frames < 1
			|| !(*Case)->TryGetArrayField(TEXT("controls"), Commands))
		{
			AddError(TEXT("Invalid benchmark case"));
			return false;
		}
		FSimulation Simulation(*this, Model);
		if (!Simulation.IsValid())
		{
			return false;
		}
		UMjcfActuatorComponent* Actuators = Simulation.GetActor()->FindComponentByClass<UMjcfActuatorComponent>();
		const TArray<FName> ActuatorNames = Actuators ? Actuators->GetActuatorNames() : TArray<FName>();
		TMap<int32, TArray<TPair<FName, double>>> Schedule;
		for (const TSharedPtr<FJsonValue>& ItemCommand : *Commands)
		{
			const TSharedPtr<FJsonObject>* Command = nullptr;
			FString Actuator;
			int32 Frame = 0;
			double Value = 0;
			if (!ItemCommand->TryGetObject(Command) || !(*Command)->TryGetStringField(TEXT("name"), Actuator)
				|| !ActuatorNames.Contains(FName(*Actuator))
				|| !(*Command)->TryGetNumberField(TEXT("frame"), Frame) || Frame < 0 || Frame >= Frames
				|| !(*Command)->TryGetNumberField(TEXT("value"), Value) || !FMath::IsFinite(Value))
			{
				AddError(FString::Printf(TEXT("Invalid or unimported control in case %s: %s"), *Name, *Actuator));
				return false;
			}
			Schedule.FindOrAdd(Frame).Emplace(FName(*Actuator), Value);
		}

		const TInlineComponentArray<UMjcfBodyComponent*> Bodies(Simulation.GetActor());
		const TInlineComponentArray<UMjcfJointComponent*> Constraints(Simulation.GetActor());
		const FString CaseName = Quote(Name);
		const double GravityZ = -Simulation.GetGravity();
		for (int32 Frame = 0; Frame <= Frames; ++Frame)
		{
			const FString Prefix = FString::Printf(TEXT("%s,%d,%.17g,"), *CaseName, Frame, GravityZ);
			const auto Sample = [&](const TCHAR* Kind, const FString& Label, const TCHAR* Channel, const TCHAR* Unit, double Value)
			{
				bFinite &= FMath::IsFinite(Value);
				Csv += FString::Printf(TEXT("%s%s,%s,%s,%s,%.17g\n"), *Prefix, Kind, *Quote(Label), Channel, Unit, Value);
			};
			for (const UMjcfBodyComponent* Body : Bodies)
			{
				if (Body->BodyName.IsEmpty())
				{
					continue;
				}
				const FVector Point = FMjcfConversion::ConvertPosition(Body->GetComponentLocation())
					/ FMath::Square(FMjcfConversion::CentimetersPerMeter);
				Sample(TEXT("body"), Body->BodyName, TEXT("x"), TEXT("m"), Point.X);
				Sample(TEXT("body"), Body->BodyName, TEXT("y"), TEXT("m"), Point.Y);
				Sample(TEXT("body"), Body->BodyName, TEXT("z"), TEXT("m"), Point.Z);
				if (bCapturePoses)
				{
					const FQuat Rotation = FMjcfConversion::ConvertRotation(Body->GetComponentQuat());
					bFinite &= !Rotation.ContainsNaN();
					Poses += FString::Printf(TEXT("%s,%d,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n"),
						*CaseName, Frame, *Quote(Body->BodyName), Point.X, Point.Y, Point.Z, Rotation.W, Rotation.X, Rotation.Y, Rotation.Z);
				}
			}
			for (const UMjcfJointComponent* Constraint : Constraints)
			{
				for (int32 Index = 0; Index < Constraint->Joints.Num(); ++Index)
				{
					const FMjcfImportedJoint& Joint = Constraint->Joints[Index];
					if (Joint.Axis == EMjcfJointAxis::Ball || Joint.Name.IsNone())
					{
						continue;
					}
					const bool bSlide = Joint.Axis <= EMjcfJointAxis::LinearZ;
					Sample(TEXT("joint"), Joint.Name.ToString(), TEXT("position"), bSlide ? TEXT("m") : TEXT("rad"), Constraint->GetPosition(Index));
					Sample(TEXT("joint"), Joint.Name.ToString(), TEXT("velocity"), bSlide ? TEXT("m/s") : TEXT("rad/s"), Constraint->GetVelocity(Index));
				}
			}
			if (const auto* Updates = Schedule.Find(Frame))
			{
				for (const auto& Update : *Updates)
				{
					Actuators->SetControl(Update.Key, Update.Value);
				}
			}
			if (Frame < Frames)
			{
				Simulation.Run(FrameTime);
			}
		}
		AddInfo(FString::Printf(TEXT("Captured %s at %d frames"), *Name, Frames + 1));
	}
	if (!bFinite || !FFileHelper::SaveStringToFile(Csv, *Output, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)
		|| (bCapturePoses && !FFileHelper::SaveStringToFile(Poses, *PoseOutput, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)))
	{
		AddError(TEXT("Benchmark produced non-finite data or could not save its capture"));
		return false;
	}
	return true;
}

// Render previously captured poses through Unreal's renderer, without resimulating physics.
IMPLEMENT_CUSTOM_SIMPLE_AUTOMATION_TEST(FMjcfNativeReplayTest, FMjcfAnyModelTest, "Schola.Mjcf.Benchmark.NativeReplay", MjcfPhysicsTest::Flags)
bool FMjcfNativeReplayTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;
	const FString Manifest = FPlatformMisc::GetEnvironmentVariable(TEXT("SCHOLA_MJCF_REPLAY_MANIFEST"));
	if (Manifest.IsEmpty())
	{
		AddInfo(TEXT("Set SCHOLA_MJCF_REPLAY_MANIFEST to render a native replay"));
		return true;
	}
	const auto LoadJson = [](const FString& File)
	{
		FString Text;
		TSharedPtr<FJsonObject> Root;
		if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root))
		{
			Root.Reset();
		}
		return Root;
	};
	const auto Root = LoadJson(Manifest);
	const TArray<TSharedPtr<FJsonValue>>* Cases = nullptr;
	if (!Root || !Root->TryGetArrayField(TEXT("cases"), Cases) || Cases->IsEmpty())
	{
		AddError(TEXT("Native replay manifest has no cases"));
		return false;
	}
	for (const auto& Item : *Cases)
	{
		const FString File = Item->AsString();
		const auto Replay = LoadJson(File);
		const TArray<TSharedPtr<FJsonValue>>* Names = nullptr;
		const TArray<TSharedPtr<FJsonValue>>* Frames = nullptr;
		FString Model, Output;
		int32 Width = 0, Height = 0;
		if (!Replay || !Replay->TryGetStringField(TEXT("model"), Model) || !Replay->TryGetStringField(TEXT("output"), Output)
			|| !Replay->TryGetArrayField(TEXT("bodies"), Names) || !Replay->TryGetArrayField(TEXT("frames"), Frames)
			|| !Replay->TryGetNumberField(TEXT("width"), Width) || !Replay->TryGetNumberField(TEXT("height"), Height)
			|| Frames->IsEmpty() || Width < 1 || Height < 1 || Width > 4096 || Height > 4096)
		{
			AddError(FString::Printf(TEXT("Invalid native replay case: %s"), *File));
			return false;
		}
		FSimulation Simulation(*this, Model);
		if (!Simulation.IsValid())
		{
			return false;
		}
		AActor* Actor = Simulation.GetActor();
		UWorld* World = Actor->GetWorld();
		TMap<FString, UMjcfBodyComponent*> ByName;
		for (UMjcfBodyComponent* Body : TInlineComponentArray<UMjcfBodyComponent*>(Actor))
		{
			Body->SetSimulatePhysics(false);
			Body->SetCollisionEnabled(ECollisionEnabled::NoCollision);
			Body->SetComponentTickEnabled(false);
			if (!Body->BodyName.IsEmpty())
			{
				ByName.Add(Body->BodyName, Body);
			}
		}
		// Captured poses are in world space. Apply attachment parents before their children.
		struct FBody
		{
			UMjcfBodyComponent* Body;
			int32 Index, Depth;
		};
		TArray<FBody> Bodies;
		for (int32 Index = 0; Index < Names->Num(); ++Index)
		{
			UMjcfBodyComponent* Body = ByName.FindRef((*Names)[Index]->AsString());
			if (!Body)
			{
				AddError(FString::Printf(TEXT("An Unreal replay body was not imported: %s"), *(*Names)[Index]->AsString()));
				return false;
			}
			int32 Depth = 0;
			for (const USceneComponent* Parent = Body->GetAttachParent(); Parent; Parent = Parent->GetAttachParent())
			{
				++Depth;
			}
			Bodies.Add({ Body, Index, Depth });
		}
		Bodies.Sort([](const FBody& A, const FBody& B) { return A.Depth < B.Depth; });
		const auto AddLight = [World](FRotator Direction, FColor Color, float Intensity, bool bShadows)
		{
			ADirectionalLight* Light = World->SpawnActor<ADirectionalLight>(FVector::ZeroVector, Direction);
			if (Light)
			{
				UDirectionalLightComponent* Component = CastChecked<UDirectionalLightComponent>(Light->GetLightComponent());
				Component->SetMobility(EComponentMobility::Movable);
				Component->SetLightColor(Color);
				Component->SetIntensity(Intensity);
				Component->SetCastShadows(bShadows);
				Light->SetActorRotation(Direction);
			}
		};
		AddLight(FRotator(-52, -44, 0), FColor(255, 242, 226), 3.8f, true);
		AddLight(FRotator(-22, 126, 0), FColor(191, 215, 255), 1.65f, false);

		ASceneCapture2D* Camera = World->SpawnActor<ASceneCapture2D>();
		if (!Camera)
		{
			AddError(TEXT("Could not spawn Unreal scene capture"));
			return false;
		}
		USceneCaptureComponent2D* Capture = Camera->GetCaptureComponent2D();
		UTextureRenderTarget2D* Target = NewObject<UTextureRenderTarget2D>(Camera);
		Target->ClearColor = FLinearColor(0.026f, 0.035f, 0.05f);
		Target->InitCustomFormat(Width, Height, PF_B8G8R8A8, false);
		Target->UpdateResourceImmediate(true);
		Capture->TextureTarget = Target;
		Capture->CaptureSource = SCS_FinalColorLDR;
		Capture->bCaptureEveryFrame = false;
		Capture->bCaptureOnMovement = false;
		Capture->ShowFlags.SetEyeAdaptation(false);
		Capture->ShowFlags.SetTemporalAA(false);
		Capture->ShowFlags.SetMotionBlur(false);
		Capture->PostProcessSettings.bOverride_DynamicGlobalIlluminationMethod = true;
		Capture->PostProcessSettings.DynamicGlobalIlluminationMethod = EDynamicGlobalIlluminationMethod::None;

		TUniquePtr<FArchive> Writer(IFileManager::Get().CreateFileWriter(*Output));
		if (!Writer)
		{
			AddError(FString::Printf(TEXT("Could not open native replay output %s"), *Output));
			return false;
		}
		TArray<FColor> Pixels;
		bool bVisible = false;
		for (const auto& Frame : *Frames)
		{
			const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
			constexpr int32 CameraFields = 10;
			constexpr int32 PoseFields = 7;
			if (!Frame->TryGetArray(Values) || Values->Num() != CameraFields + Bodies.Num() * PoseFields)
			{
				AddError(TEXT("Native replay frame has incorrect camera or body field count"));
				return false;
			}
			const auto Number = [Values](int32 Index) { return (*Values)[Index]->AsNumber(); };
			const auto Vector = [&Number](int32 Index) { return FVector(Number(Index), Number(Index + 1), Number(Index + 2)); };
			for (const FBody& Body : Bodies)
			{
				const int32 Offset = CameraFields + Body.Index * PoseFields;
				const FVector Location = FMjcfConversion::ConvertPosition(Vector(Offset));
				const FQuat Rotation(Number(Offset + 4), Number(Offset + 5), Number(Offset + 6), Number(Offset + 3));
				Body.Body->SetWorldLocationAndRotation(Location, FMjcfConversion::ConvertRotation(Rotation), false, nullptr, ETeleportType::TeleportPhysics);
			}
			Camera->SetActorLocationAndRotation(FMjcfConversion::ConvertPosition(Vector(0)),
				FRotationMatrix::MakeFromXZ(FMjcfConversion::ConvertDirection(Vector(3)), FMjcfConversion::ConvertDirection(Vector(6))).Rotator());
			Capture->FOVAngle = Number(9);
			World->SendAllEndOfFrameUpdates();
			Capture->CaptureScene();
			FReadSurfaceDataFlags ReadFlags(RCM_UNorm);
			ReadFlags.SetLinearToGamma(false);
			if (!Target->GameThread_GetRenderTargetResource()->ReadPixels(Pixels, ReadFlags) || Pixels.Num() != Width * Height)
			{
				AddError(TEXT("Failed reading pixels from the Unreal renderer; do not use -nullrhi"));
				return false;
			}
			if (!bVisible && !Pixels.IsEmpty())
			{
				const FColor First = Pixels[0];
				bVisible = Pixels.ContainsByPredicate([First](const FColor& Pixel)
				{
					return FMath::Abs(int32(Pixel.R) - First.R) > 20 || FMath::Abs(int32(Pixel.G) - First.G) > 20
						|| FMath::Abs(int32(Pixel.B) - First.B) > 20;
				});
			}
			Writer->Serialize(Pixels.GetData(), Pixels.Num() * sizeof(FColor)); // BGRA8 on Windows.
		}
		if (!Writer->Close() || !bVisible)
		{
			AddError(FString::Printf(TEXT("Native replay %s failed to write or rendered blank frames"), *File));
			return false;
		}
		AddInfo(FString::Printf(TEXT("Rendered %d native Unreal frames to %s"), Frames->Num(), *Output));
	}
	return true;
}

/**
 * Simulates the model named by SCHOLA_MJCF_PHYSICS_MODEL, such as a RoboCasa kitchen export, and reports what it has
 * (moving bodies, joints, and actuators), how far everything drifts in five seconds with no controls, and how far each
 * actuator moves its joint. Fails if a body flies away or an actuator doesn't move its joint.
 */
IMPLEMENT_CUSTOM_SIMPLE_AUTOMATION_TEST(FMjcfPhysicsModelTest, FMjcfAnyModelTest, "Schola.Mjcf.Physics.Model", MjcfPhysicsTest::Flags)
bool FMjcfPhysicsModelTest::RunTest(const FString& Parameters)
{
	using namespace MjcfPhysicsTest;

	const FString Model = FPlatformMisc::GetEnvironmentVariable(TEXT("SCHOLA_MJCF_PHYSICS_MODEL"));
	if (Model.IsEmpty())
	{
		AddInfo(TEXT("Set SCHOLA_MJCF_PHYSICS_MODEL to an MJCF file to run this test"));
		return true;
	}
	FSimulation Simulation(*this, Model);
	if (!Simulation.IsValid())
	{
		return false;
	}

	struct FJoint
	{
		UMjcfJointComponent* Constraint;
		int32 Index;
		double Start;
	};
	TInlineComponentArray<UMjcfBodyComponent*> Bodies(Simulation.GetActor());
	TInlineComponentArray<UMjcfJointComponent*> Constraints(Simulation.GetActor());
	TArray<FJoint> Joints;
	TSet<const USceneComponent*> Jointed;
	int32 NumHinges = 0;
	int32 NumSlides = 0;
	int32 NumBalls = 0;
	for (UMjcfJointComponent* Constraint : Constraints)
	{
		// The importer puts each constraint under the body it holds.
		Jointed.Add(Constraint->GetAttachParent());
		for (int32 Index = 0; Index < Constraint->Joints.Num(); ++Index)
		{
			const EMjcfJointAxis Axis = Constraint->Joints[Index].Axis;
			++(Axis == EMjcfJointAxis::Ball ? NumBalls : Axis <= EMjcfJointAxis::LinearZ ? NumSlides : NumHinges);
			Joints.Add({ Constraint, Index, Constraint->GetPosition(Index) });
		}
	}
	// Bodies with joints are simulated, and bodies without joints move with the simulated body they are attached to.
	TArray<UMjcfBodyComponent*> Moving;
	TArray<FVector> Starts;
	int32 NumFree = 0;
	int32 NumCarried = 0;
	for (UMjcfBodyComponent* Body : Bodies)
	{
		if (Body->IsSimulatingPhysics())
		{
			Moving.Add(Body);
			Starts.Add(Body->GetComponentLocation());
			NumFree += Jointed.Contains(Body) ? 0 : 1;
			continue;
		}
		for (const USceneComponent* Parent = Body->GetAttachParent(); Parent; Parent = Parent->GetAttachParent())
		{
			if (Parent->IsSimulatingPhysics())
			{
				++NumCarried;
				break;
			}
		}
	}
	const UMjcfActuatorComponent* Actuators = Simulation.GetActor()->FindComponentByClass<UMjcfActuatorComponent>();
	AddInfo(FString::Printf(TEXT("%d bodies, %d of which move: %d free, %d on %d hinge, %d slide, and %d ball joints, and %d fixed to those; %d actuators"), Bodies.Num(),
		Moving.Num() + NumCarried, NumFree, Moving.Num() - NumFree, NumHinges, NumSlides, NumBalls, NumCarried, Actuators ? Actuators->Actuators.Num() : 0));

	// With no controls, free bodies should stay where they rest and held joints where they are.
	constexpr double RestSeconds = 5.0;
	const double WallStart = FPlatformTime::Seconds();
	Simulation.Run(RestSeconds);
	AddInfo(FString::Printf(TEXT("Simulating %.0f s took %.1f s"), RestSeconds, FPlatformTime::Seconds() - WallStart));
	for (int32 Index = 0; Index < Moving.Num(); ++Index)
	{
		const double Moved = FVector::Dist(Moving[Index]->GetComponentLocation(), Starts[Index]) / FMjcfConversion::CentimetersPerMeter;
		if (!Jointed.Contains(Moving[Index]) || Moved > 0.05)
		{
			AddInfo(FString::Printf(TEXT("Body %s moved %.3f m"), *Moving[Index]->BodyName, Moved));
		}
		// Not (Moved < 10) is also true when the position is no longer a number.
		if (!(Moved < 10))
		{
			AddError(FString::Printf(TEXT("Body %s flew away"), *Moving[Index]->BodyName));
		}
	}
	for (const FJoint& Joint : Joints)
	{
		const double Moved = Joint.Constraint->GetPosition(Joint.Index) - Joint.Start;
		if (FMath::Abs(Moved) > 0.02)
		{
			AddInfo(FString::Printf(TEXT("Joint %s moved by %.3f"), *Joint.Constraint->Joints[Joint.Index].Name.ToString(), Moved));
		}
	}

	// Each actuator should move its joint one way with its highest control and the other way with its lowest.
	for (const FMjcfImportedActuator& Actuator : Actuators ? Actuators->Actuators : TArray<FMjcfImportedActuator>())
	{
		int32 Index = INDEX_NONE;
		const UMjcfJointComponent* Constraint = Simulation.GetJointComponent(*Actuator.Joint.ToString(), &Index);
		if (!Constraint)
		{
			continue;
		}
		const bool bTurns = Constraint->Joints[Index].Axis > EMjcfJointAxis::LinearZ;
		const FVector2D Range = Actuator.bControlLimited ? Actuator.ControlRange : FVector2D(-1, 1);
		// Adding up the movement of each frame follows a wheel through more than half a turn, where its angle wraps around.
		double Previous = Constraint->GetPosition(Index);
		double Travel = 0;
		const auto AddTravel = [&]()
		{
			const double Position = Constraint->GetPosition(Index);
			Travel += bTurns ? FMath::UnwindRadians(Position - Previous) : Position - Previous;
			Previous = Position;
		};
		Simulation.SetControl(*Actuator.Name.ToString(), Range.Y);
		Simulation.Run(0.5, AddTravel);
		const double Up = Travel;
		Simulation.SetControl(*Actuator.Name.ToString(), Range.X);
		Simulation.Run(0.5, AddTravel);
		const double Down = Travel - Up;
		Simulation.SetControl(*Actuator.Name.ToString(), FMath::Clamp(0.0, Range.X, Range.Y));
		AddInfo(FString::Printf(TEXT("Actuator %s moved joint %s by %.3f with a control of %g, then by %.3f with %g"), *Actuator.Name.ToString(), *Actuator.Joint.ToString(), Up, Range.Y, Down, Range.X));
		// A joint that is already at the end of its range can only move one of the two ways.
		TestTrue(FString::Printf(TEXT("Actuator %s moves its joint further up with its highest control than with its lowest"), *Actuator.Name.ToString()), Up - Down > 0.01);
	}
	return true;
}

#endif
