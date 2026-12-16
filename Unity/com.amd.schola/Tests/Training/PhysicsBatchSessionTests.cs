// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AMD.Schola.Training;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Training
{
    public sealed class PhysicsRewardProbe : MonoBehaviour, IReward, IEpisodeStatus
    {
        public int Length = int.MaxValue;
        public Rigidbody Other;
        public float OtherPosition;
        int m_Count;

        public float ComputeReward()
        {
            m_Count++;
            if (Other != null)
                OtherPosition = Other.position.x;
            return transform.position.x;
        }

        public void GetStatus(out bool terminated, out bool truncated)
        {
            terminated = m_Count >= Length;
            truncated = false;
        }

        public void OnEpisodeReset()
        {
            m_Count = 0;
        }
    }

    public sealed class PhysicsBatchSessionTests
    {
        readonly List<GameObject> m_Objects = new List<GameObject>();
        readonly List<Rigidbody> m_Bodies = new List<Rigidbody>();
        readonly List<PhysicsRewardProbe> m_Probes = new List<PhysicsRewardProbe>();
        TrainingBatchSession m_Batch;
        SimulationMode m_Mode;

        [SetUp]
        public void Setup()
        {
            m_Mode = Physics.simulationMode;
        }

        [TearDown]
        public void Cleanup()
        {
            m_Batch?.Dispose();
            foreach (var item in m_Objects)
                UnityEngine.Object.DestroyImmediate(item);
            m_Objects.Clear();
            m_Bodies.Clear();
            m_Probes.Clear();
            Physics.simulationMode = m_Mode;
        }

        IScholaEnvironment Environment(string name)
        {
            var root = new GameObject(name);
            m_Objects.Add(root);
            var body = root.AddComponent<Rigidbody>();
            body.useGravity = false;
            m_Bodies.Add(body);
            var agent = root.AddComponent<ScholaAgent>();
            var sensor = root.AddComponent<PositionSensor>();
            var movement = root.AddComponent<MovementActuator>();
            movement.Axes = ActuatorAxes.X;
            movement.LocalSpace = false;
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { movement });
            m_Probes.Add(root.AddComponent<PhysicsRewardProbe>());
            var env = root.AddComponent<MultiAgentEnvironment>();
            env.AddAgent("bot", agent);
            return env;
        }

        TrainingResponse Handle(string command, int resetMode = 2, float action = 1)
        {
            var request = new TrainingRequest { command = command, autoreset = resetMode };
            if (command == "step" || command == "reset")
                request.environments = m_Bodies
                    .Select(
                        (_, i) =>
                            new TrainingEnvironmentRequest
                            {
                                id = i,
                                actions = new[]
                                {
                                    new TrainingAgentAction
                                    {
                                        id = "bot",
                                        action = TrainingWire.EncodePoint(
                                            new DictPoint
                                            {
                                                Points =
                                                {
                                                    ["movement"] = new BoxPoint
                                                    {
                                                        Values = { action },
                                                    },
                                                },
                                            }
                                        ),
                                    },
                                },
                            }
                    )
                    .ToArray();
            return m_Batch.Handle(request);
        }

        void Start(int mode = 2)
        {
            m_Batch = new TrainingBatchSession(new[] { Environment("a"), Environment("b") }, 0.02f);
            Assert.That(Handle("start", mode).ok, Is.True);
            Assert.That(Handle("reset").ok, Is.True);
        }

        [TestCase(false)]
        [TestCase(true)]
        public void LegacyStepRejectsPhysicsBeforeApplyingAnyAction(bool singleAgent)
        {
            var env = Environment("legacy");
            if (singleAgent)
            {
                var root = m_Objects[0];
                UnityEngine.Object.DestroyImmediate(root.GetComponent<MultiAgentEnvironment>());
                var single = root.AddComponent<SingleAgentEnvironment>();
                single.SetAgent(root.GetComponent<ScholaAgent>());
                env = single.AsTrainingEnvironment();
            }
            env.Initialize();
            env.Reset();
            var id = singleAgent ? SingleAgentAdapter.DefaultAgentId : "bot";
            var action = new DictPoint
            {
                Points = { ["movement"] = new BoxPoint { Values = { 1f } } },
            };
            var error = Assert.Throws<InvalidOperationException>(() =>
                env.Step(new Dictionary<string, Point> { [id] = action })
            );
            StringAssert.Contains("Dedicated Physics", error.Message);
            var previous = Physics.simulationMode;
            try
            {
                Physics.simulationMode = SimulationMode.Script;
                ((IPhasedScholaEnvironment)env).ApplyPhysics(.02f);
                Physics.Simulate(.02f);
                Assert.That(
                    m_Bodies[0].linearVelocity,
                    Is.EqualTo(Vector3.zero),
                    "Rejected Step must not store a held movement command."
                );
            }
            finally
            {
                Physics.simulationMode = previous;
            }
        }

        [Test]
        public void SharedSceneAdvancesOnceAndBothActionsPrecedeObservations()
        {
            Start();
            m_Probes[0].Other = m_Bodies[1];
            m_Probes[1].Other = m_Bodies[0];
            var response = Handle("step");
            Assert.That(response.ok, Is.True, response.error);
            foreach (var body in m_Bodies)
                Assert.That(body.position.x, Is.EqualTo(0.004).Within(0.0001));
            foreach (var probe in m_Probes)
                Assert.That(probe.OtherPosition, Is.EqualTo(0.004).Within(0.0001));
            Assert.That(Physics.simulationMode, Is.EqualTo(SimulationMode.Script));
            m_Batch.Dispose();
            Assert.That(Physics.simulationMode, Is.EqualTo(m_Mode));
        }

        [Test]
        public void InvalidBatchRetainsClockAndResetClearsVelocityAndCommands()
        {
            Start();
            Assert.That(Handle("step").ok, Is.True);
            var positions = m_Bodies.Select(b => b.position).ToArray();
            TrainingLogAssert.ExpectException();
            Assert.That(Handle("step", action: 2).ok, Is.False);
            Assert.That(Physics.simulationMode, Is.EqualTo(SimulationMode.Script));
            for (var i = 0; i < m_Bodies.Count; i++)
                Assert.That(m_Bodies[i].position, Is.EqualTo(positions[i]));
            Assert.That(Handle("reset").ok, Is.True);
            foreach (var body in m_Bodies)
            {
                Assert.That(body.position, Is.EqualTo(Vector3.zero));
                Assert.That(body.linearVelocity, Is.EqualTo(Vector3.zero));
            }
            Assert.That(Handle("step", action: 0).ok, Is.True);
            foreach (var body in m_Bodies)
                Assert.That(body.position, Is.EqualTo(Vector3.zero));
        }

        [Test]
        public void CompletedBodyRemainsFrozenWhileAnotherEnvironmentSteps()
        {
            Start();
            m_Probes[0].Length = 1;
            Assert.That(Handle("step").ok, Is.True);
            var position = m_Bodies[0].position;
            Assert.That(m_Bodies[0].isKinematic, Is.True);
            m_Bodies[0].useGravity = true;
            for (var i = 0; i < 4; i++)
                Assert.That(Handle("step").ok, Is.True);
            Assert.That(m_Bodies[0].position, Is.EqualTo(position));
            Assert.That(m_Bodies[1].position.x, Is.GreaterThan(position.x));
            m_Batch.Dispose();
            Assert.That(m_Bodies[0].isKinematic, Is.False);
        }

        [Test]
        public void NextStepResetOnlyBodyDoesNotAdvanceWithOtherWorlds()
        {
            Start(1);
            m_Probes[0].Length = 1;
            Assert.That(Handle("step").ok, Is.True);
            Assert.That(Handle("step").ok, Is.True);
            Assert.That(m_Bodies[0].position, Is.EqualTo(Vector3.zero));
            Assert.That(m_Bodies[1].position.x, Is.EqualTo(0.012).Within(0.0001));
        }

        [Test]
        public void SameStepCollectsAllTerminalStatesBeforeAnyReset()
        {
            Start(0);
            foreach (var probe in m_Probes)
                probe.Length = 1;
            m_Probes[0].Other = m_Bodies[1];
            m_Probes[1].Other = m_Bodies[0];
            var response = Handle("step");
            Assert.That(response.ok, Is.True, response.error);
            foreach (var env in response.environments)
            {
                Assert.That(env.hasInitial, Is.True);
                Assert.That(env.states[0].reward, Is.EqualTo(0.004).Within(0.0001));
                Assert.That(
                    env.initialStates[0].observations.Last(n => n.kind == "box").values[0],
                    Is.Zero
                );
            }
            foreach (var probe in m_Probes)
                Assert.That(probe.OtherPosition, Is.EqualTo(0.004).Within(0.0001));
        }

        [Test]
        public void DedicatedBatchValidatesOnceAndAppliesOnlyTheLastKeyWinner()
        {
            var env = Environment("duplicates");
            var root = m_Objects[0];
            var shadowed = root.AddComponent<PhysicsValidationProbe>();
            var winner = root.AddComponent<PhysicsValidationProbe>();
            root.GetComponent<ScholaAgent>().SetActuators(new IActuator[] { shadowed, winner });
            m_Batch = new TrainingBatchSession(new[] { env }, .02f);
            LogAssert.Expect(LogType.Warning, new Regex("Duplicate action key 'movement'"));
            Assert.That(Handle("start").ok, Is.True);
            Assert.That(Handle("reset").ok, Is.True);
            var result = Handle("step");
            Assert.That(result.ok, Is.True, result.error);
            Assert.That(winner.ValidateCalls, Is.EqualTo(1));
            Assert.That(winner.ActCalls, Is.EqualTo(1));
            Assert.That(winner.PhysicsCalls, Is.EqualTo(1));
            Assert.That(shadowed.ValidateCalls, Is.Zero);
            Assert.That(shadowed.ActCalls, Is.Zero);
            Assert.That(shadowed.PhysicsCalls, Is.Zero);
            Assert.That(m_Bodies[0].position.x, Is.EqualTo(.004f).Within(.0001));
        }

        public sealed class PhysicsValidationProbe : MonoBehaviour, IActuator, IPhysicsActuator
        {
            public int ValidateCalls,
                ActCalls,
                PhysicsCalls;
            float m_Input = 1;
            public string ActionKey => "movement";
            public Rigidbody Body => GetComponent<Rigidbody>();

            public void InitActuator() { }

            public Space GetActionSpace() =>
                new BoxSpace { Dimensions = { new BoxSpaceDimension(-1, 1) } };

            public void ValidateAction(Point action) => ValidateCalls++;

            public void TakeAction(Point action)
            {
                ActCalls++;
                m_Input = ((BoxPoint)action).Values[0];
            }

            public void ApplyPhysics(float deltaTime)
            {
                PhysicsCalls++;
                Body.AddForce(Vector3.right * (10 * m_Input), ForceMode.Acceleration);
            }

            public void ClearPhysicsAction() => m_Input = 0;
        }

        [Test]
        public void PhysicsOwnershipIsExclusive()
        {
            Start();
            Assert.Throws<InvalidOperationException>(() =>
                PhysicsStepCoordinator.AcquireInference(m_Bodies, this)
            );
            var second = new TrainingBatchSession(new[] { Environment("other") }, 0.02f);
            try
            {
                TrainingLogAssert.ExpectException();
                Assert.That(second.Handle(new TrainingRequest { command = "start" }).ok, Is.False);
            }
            finally
            {
                second.Dispose();
            }
            Assert.That(Physics.simulationMode, Is.EqualTo(SimulationMode.Script));
        }
    }
}
