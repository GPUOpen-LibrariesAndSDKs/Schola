// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;
using System.Reflection;
using System.Text.RegularExpressions;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Policies
{
    /// <summary>
    /// Tests the PolicyRunner boilerplate.
    /// </summary>
    public sealed class PolicyRunnerTests
    {
        const string ReachTargetPath =
            "Packages/com.amd.schola/Tests/EditMode/Policies/TestModels/reach_target.onnx";
        const string CartPolePath =
            "Packages/com.amd.schola/Tests/EditMode/Policies/TestModels/cartpole.onnx";

        GameObject m_AgentObject;
        GameObject m_TargetObject;
        GameObject m_RunnerObject;
        ScholaAgent m_Agent;
        PolicyRunner m_Runner;

        [SetUp]
        public void SetUp()
        {
            m_AgentObject = new GameObject("Agent");
            m_TargetObject = new GameObject("Target");

            var agentSensor = m_AgentObject.AddComponent<PositionSensor>();
            agentSensor.ObservationKey = "agent_position";
            var targetSensor = m_TargetObject.AddComponent<PositionSensor>();
            targetSensor.ObservationKey = "target_position";

            var actuator = m_AgentObject.AddComponent<TranslateActuator>();
            actuator.MaxDisplacement = 0.1f;

            m_Agent = m_AgentObject.AddComponent<ScholaAgent>();
            m_Agent.SetSensors(new[] { agentSensor, targetSensor });
            m_Agent.SetActuators(new[] { actuator });

            m_RunnerObject = new GameObject("Policy Runner");
            m_Runner = m_RunnerObject.AddComponent<PolicyRunner>();
            m_Runner.SetAgents(new[] { m_Agent });
        }

        [TearDown]
        public void TearDown()
        {
            // OnDestroy does not run for components destroyed in Edit Mode, so free the model here.
            m_Runner.StopRunning();
            Object.DestroyImmediate(m_RunnerObject);
            Object.DestroyImmediate(m_TargetObject);
            Object.DestroyImmediate(m_AgentObject);
        }

        [Test]
        public void StartRunning_WithMatchingModel_IsRunning()
        {
            m_Runner.Model = LoadModel(ReachTargetPath);

            Assert.That(m_Runner.StartRunning(), Is.True);
            Assert.That(m_Runner.IsRunning, Is.True);
        }

        [Test]
        public void StopRunning_StopsTheRunner()
        {
            m_Runner.Model = LoadModel(ReachTargetPath);
            Assert.That(m_Runner.StartRunning(), Is.True);

            m_Runner.StopRunning();

            Assert.That(m_Runner.IsRunning, Is.False);
        }

        [Test]
        public void Update_WithFramesPerStep_StepsOnlyEveryNthFrame()
        {
            m_AgentObject.transform.position = new Vector3(2f, 0f, 0f);
            m_Runner.Model = LoadModel(ReachTargetPath);
            m_Runner.FramesPerStep = 3;
            Assert.That(m_Runner.StartRunning(), Is.True);

            RunUpdate();
            RunUpdate();
            Assert.That(m_AgentObject.transform.position, Is.EqualTo(new Vector3(2f, 0f, 0f)));

            RunUpdate();
            Assert.That(m_AgentObject.transform.position, Is.Not.EqualTo(new Vector3(2f, 0f, 0f)));
        }

        [Test]
        public void FramesPerStep_BelowOne_IsClampedToOne()
        {
            m_Runner.FramesPerStep = 0;

            Assert.That(m_Runner.FramesPerStep, Is.EqualTo(1));
        }

        [Test]
        public void Update_WhenStepFails_StopsRunning()
        {
            m_Runner.Model = LoadModel(ReachTargetPath);
            Assert.That(m_Runner.StartRunning(), Is.True);

            Object.DestroyImmediate(m_Agent);

            LogAssert.Expect(LogType.Error, new Regex("All agents were destroyed"));
            LogAssert.Expect(LogType.Error, new Regex("Step failed, stopping"));
            RunUpdate();

            Assert.That(m_Runner.IsRunning, Is.False);
        }

        [Test]
        public void StartRunning_ModelForDifferentAgent_FailsWithClearError()
        {
            m_Runner.Model = LoadModel(CartPolePath);

            LogAssert.Expect(LogType.Error, new Regex("Model has no input named"));
            LogAssert.Expect(LogType.Error, new Regex("Policy could not be initialised"));
            Assert.That(m_Runner.StartRunning(), Is.False);
            Assert.That(m_Runner.IsRunning, Is.False);
        }

        [Test]
        public void EnvironmentModeRejectsRigidbodyBeforeInitializingItsCommands()
        {
            var body = m_AgentObject.AddComponent<Rigidbody>();
            body.useGravity = false;
            var movement = m_AgentObject.AddComponent<MovementActuator>();
            m_Agent.SetActuators(new IActuator[] { movement });
            var env = m_AgentObject.AddComponent<SingleAgentEnvironment>();
            env.SetAgent(m_Agent);
            m_Runner.Environment = env;
            m_Runner.Model = LoadModel(ReachTargetPath);
            LogAssert.Expect(
                LogType.Exception,
                new Regex("Environment-mode Policy Runner uses synchronous Step")
            );
            LogAssert.Expect(LogType.Error, new Regex("Failed to initialize environment"));
            Assert.That(m_Runner.StartRunning(), Is.False);
            Assert.That(m_Runner.IsRunning, Is.False);
        }

        [Test]
        public void StartRunning_NoModel_Fails()
        {
            LogAssert.Expect(LogType.Error, new Regex("No model assigned"));
            Assert.That(m_Runner.StartRunning(), Is.False);
        }

        [Test]
        public void StartRunning_NoAgents_Fails()
        {
            m_Runner.Model = LoadModel(ReachTargetPath);
            m_Runner.SetAgents(new ScholaAgent[0]);

            LogAssert.Expect(LogType.Error, new Regex("No agents assigned"));
            Assert.That(m_Runner.StartRunning(), Is.False);
        }

        [Test]
        public void PhysicsRunner_HoldsMovementBetweenDecisions_AndClearsOnStop()
        {
            var body = m_AgentObject.AddComponent<Rigidbody>();
            body.useGravity = false;
            body.linearDamping = 0;
            var movement = m_AgentObject.AddComponent<MovementActuator>();
            movement.ActionKey = "translate";
            movement.Body = body;
            movement.Axes = ActuatorAxes.X | ActuatorAxes.Y | ActuatorAxes.Z;
            movement.Acceleration = 10;
            m_Agent.SetActuators(new IActuator[] { movement });
            m_AgentObject.transform.position = new Vector3(2, 0, 0);
            m_Runner.Model = LoadModel(ReachTargetPath);
            m_Runner.PhysicsStepping = true;
            m_Runner.FramesPerStep = 3;
            var previous = Physics.simulationMode;
            Assert.That(m_Runner.StartRunning(), Is.True);
            try
            {
                Physics.simulationMode = SimulationMode.Script;
                Physics.SyncTransforms();
                RunFixedUpdate();
                Physics.Simulate(Time.fixedDeltaTime);
                var first = body.linearVelocity.x;
                Assert.That(first, Is.LessThan(0));
                RunFixedUpdate();
                Physics.Simulate(Time.fixedDeltaTime);
                Assert.That(body.linearVelocity.x, Is.EqualTo(first * 2).Within(0.001f));
                m_Runner.StopRunning();
                body.linearVelocity = Vector3.zero;
                movement.ApplyPhysics(Time.fixedDeltaTime);
                Physics.Simulate(Time.fixedDeltaTime);
                Assert.That(body.linearVelocity, Is.EqualTo(Vector3.zero));
            }
            finally
            {
                m_Runner.StopRunning();
                Physics.simulationMode = previous;
            }
        }

        [Test]
        public void ShadowedPhysicsActuatorDoesNotRequirePhysicsStepping()
        {
            m_AgentObject.AddComponent<Rigidbody>().useGravity = false;
            var shadowed = m_AgentObject.AddComponent<MovementActuator>();
            shadowed.ActionKey = "translate";
            m_Agent.SetActuators(
                new IActuator[] { shadowed, m_AgentObject.GetComponent<TranslateActuator>() }
            );
            m_Runner.Model = LoadModel(ReachTargetPath);
            LogAssert.Expect(LogType.Warning, new Regex("Duplicate action key 'translate'"));
            Assert.That(m_Runner.StartRunning(), Is.True);
        }

        [Test]
        public void PhysicsRunnerUsesLastKeyWinnerAndInitializesEachComponentOnce()
        {
            var body = m_AgentObject.AddComponent<Rigidbody>();
            body.useGravity = false;
            var shadowed = m_AgentObject.AddComponent<PhysicsLifecycleProbe>();
            var winner = m_AgentObject.AddComponent<PhysicsLifecycleProbe>();
            m_Agent.SetActuators(new IActuator[] { shadowed, winner });
            m_Runner.Model = LoadModel(ReachTargetPath);
            m_Runner.PhysicsStepping = true;
            m_Runner.FramesPerStep = 3;
            LogAssert.Expect(LogType.Warning, new Regex("Duplicate action key 'translate'"));
            Assert.That(m_Runner.StartRunning(), Is.True);
            Assert.That(shadowed.InitCalls, Is.EqualTo(1));
            Assert.That(winner.InitCalls, Is.EqualTo(1));
            RunFixedUpdate();
            RunFixedUpdate();
            Assert.That(shadowed.ValidateCalls, Is.Zero);
            Assert.That(shadowed.ActCalls, Is.Zero);
            Assert.That(shadowed.PhysicsCalls, Is.Zero);
            Assert.That(winner.ValidateCalls, Is.EqualTo(1));
            Assert.That(winner.ActCalls, Is.EqualTo(1));
            Assert.That(winner.PhysicsCalls, Is.EqualTo(2));
        }

        public sealed class PhysicsLifecycleProbe : MonoBehaviour, IActuator, IPhysicsActuator
        {
            public int InitCalls,
                ValidateCalls,
                ActCalls,
                PhysicsCalls;
            public string ActionKey => "translate";
            public Rigidbody Body => GetComponent<Rigidbody>();

            public void InitActuator() => InitCalls++;

            public Space GetActionSpace() =>
                new BoxSpace
                {
                    Dimensions =
                    {
                        new BoxSpaceDimension(-1, 1),
                        new BoxSpaceDimension(-1, 1),
                        new BoxSpaceDimension(-1, 1),
                    },
                };

            public void ValidateAction(Point action) => ValidateCalls++;

            public void TakeAction(Point action) => ActCalls++;

            public void ApplyPhysics(float deltaTime) => PhysicsCalls++;

            public void ClearPhysicsAction() { }
        }

        [Test]
        public void ConflictingRunner_DoesNotClearTheOwnersHeldMovement()
        {
            var body = m_AgentObject.AddComponent<Rigidbody>();
            body.useGravity = false;
            var movement = m_AgentObject.AddComponent<MovementActuator>();
            movement.ActionKey = "translate";
            movement.Axes = ActuatorAxes.X | ActuatorAxes.Y | ActuatorAxes.Z;
            m_Agent.SetActuators(new IActuator[] { movement });
            m_AgentObject.transform.position = new Vector3(2, 0, 0);
            m_Runner.Model = LoadModel(ReachTargetPath);
            m_Runner.PhysicsStepping = true;
            Assert.That(m_Runner.StartRunning(), Is.True);
            var otherObject = new GameObject("conflicting runner");
            var other = otherObject.AddComponent<PolicyRunner>();
            var previous = Physics.simulationMode;
            try
            {
                Physics.simulationMode = SimulationMode.Script;
                RunFixedUpdate();
                Physics.Simulate(Time.fixedDeltaTime);
                body.linearVelocity = Vector3.zero;
                Physics.simulationMode = previous;
                other.SetAgents(new[] { m_Agent });
                other.Model = m_Runner.Model;
                other.PhysicsStepping = true;
                LogAssert.Expect(LogType.Error, new Regex("conflicts with another physics owner"));
                Assert.That(other.StartRunning(), Is.False);
                Physics.simulationMode = SimulationMode.Script;
                movement.ApplyPhysics(Time.fixedDeltaTime);
                Physics.Simulate(Time.fixedDeltaTime);
                Assert.That(
                    body.linearVelocity.x,
                    Is.LessThan(0),
                    "Rejected initialization must preserve the owner's command."
                );
            }
            finally
            {
                other.StopRunning();
                Object.DestroyImmediate(otherObject);
                m_Runner.StopRunning();
                Physics.simulationMode = previous;
            }
        }

        void RunFixedUpdate()
        {
            typeof(PolicyRunner)
                .GetMethod("FixedUpdate", BindingFlags.Instance | BindingFlags.NonPublic)
                .Invoke(m_Runner, null);
        }

        // PolicyRunner.Update does not run in Edit Mode, so this drives the same
        // stepper/policy/agent loop directly. Without action clamping, the first step would
        // throw because TranslateActuator rejects the model's raw output (about +/-2).
        [Test]
        public void TrainedModel_MovesAgentToTarget_WithinActuatorBounds()
        {
            m_AgentObject.transform.position = new Vector3(2f, 0f, 0f);
            m_TargetObject.transform.position = Vector3.zero;

            var policy = new SentisPolicy(LoadModel(ReachTargetPath));
            try
            {
                var stepper = new SimpleStepper();
                Assert.That(stepper.Init(new List<IAgent> { m_Agent }, policy), Is.True);

                for (var i = 0; i < 60; i++)
                {
                    Assert.That(stepper.Step(), Is.True, $"Step {i} failed");
                }
            }
            finally
            {
                policy.Dispose();
            }

            Assert.That(
                Vector3.Distance(m_AgentObject.transform.position, Vector3.zero),
                Is.LessThan(0.5f)
            );
        }

        public sealed class TerminateAfterStepsStatus : MonoBehaviour, IEpisodeStatus
        {
            public int TerminateOnStep = 2;
            public int Steps;
            public int Resets;

            public void OnEpisodeReset()
            {
                Steps = 0;
                Resets++;
            }

            public void GetStatus(out bool terminated, out bool truncated)
            {
                Steps++;
                terminated = Steps >= TerminateOnStep;
                truncated = false;
            }
        }

        [Test]
        public void EnvironmentMode_StepsAndAutoResetsWhenEpisodeEnds()
        {
            var startPosition = new Vector3(2f, 0f, 0f);
            m_AgentObject.transform.position = startPosition;
            var environment = m_RunnerObject.AddComponent<SingleAgentEnvironment>();
            environment.SetAgent(m_Agent);
            var status = m_AgentObject.AddComponent<TerminateAfterStepsStatus>();
            status.TerminateOnStep = 2;

            m_Runner.Environment = environment;
            m_Runner.AutoResetOnEpisodeEnd = true;
            m_Runner.ResetDelaySeconds = 0f;
            m_Runner.Model = LoadModel(ReachTargetPath);

            Assert.That(m_Runner.StartRunning(), Is.True);
            Assert.That(status.Resets, Is.EqualTo(1));

            RunUpdate();
            Assert.That(m_AgentObject.transform.position, Is.Not.EqualTo(startPosition));
            Assert.That(status.Resets, Is.EqualTo(1));

            RunUpdate();
            Assert.That(status.Resets, Is.EqualTo(2));
            Assert.That(m_AgentObject.transform.position, Is.EqualTo(startPosition));
            Assert.That(m_Runner.IsRunning, Is.True);
        }

        [Test]
        public void EnvironmentMode_AutoResetDisabled_StopsWhenEpisodeEnds()
        {
            m_AgentObject.transform.position = new Vector3(2f, 0f, 0f);
            var environment = m_RunnerObject.AddComponent<SingleAgentEnvironment>();
            environment.SetAgent(m_Agent);
            var status = m_AgentObject.AddComponent<TerminateAfterStepsStatus>();
            status.TerminateOnStep = 1;

            m_Runner.Environment = environment;
            m_Runner.AutoResetOnEpisodeEnd = false;
            m_Runner.Model = LoadModel(ReachTargetPath);

            Assert.That(m_Runner.StartRunning(), Is.True);

            RunUpdate();
            Assert.That(m_Runner.IsRunning, Is.False);
        }

        // Update is private and Unity does not call it in Edit Mode, so call it directly.
        void RunUpdate()
        {
            typeof(PolicyRunner)
                .GetMethod("Update", BindingFlags.Instance | BindingFlags.NonPublic)
                .Invoke(m_Runner, null);
        }

        static ModelAsset LoadModel(string path)
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(path);
            Assert.That(model, Is.Not.Null, $"Test model missing at {path}");
            return model;
        }
    }
}
