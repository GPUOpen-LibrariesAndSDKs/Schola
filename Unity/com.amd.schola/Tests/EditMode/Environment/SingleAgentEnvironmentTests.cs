// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using AMD.Schola;
using NUnit.Framework;
using UnityEngine;

namespace AMD.Schola.Tests.Environment
{
    public sealed class SingleAgentEnvironmentTests
    {
        GameObject m_Root;
        SingleAgentEnvironment m_Environment;

        [SetUp]
        public void SetUp()
        {
            m_Root = new GameObject("SingleAgentEnvironment");
            m_Environment = m_Root.AddComponent<SingleAgentEnvironment>();

            var agentGo = new GameObject("ScholaAgent");
            agentGo.transform.SetParent(m_Root.transform);
            agentGo.transform.localPosition = ScholaEnvironmentTestFixture.StartPose;

            var sensor = agentGo.AddComponent<PositionSensor>();
            sensor.ObservationKey = ScholaEnvironmentTestFixture.PositionKey;
            var actuator = agentGo.AddComponent<TranslateActuator>();
            actuator.ActionKey = ScholaEnvironmentTestFixture.TranslateKey;
            agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedEpisodeStatus>();

            var agent = agentGo.AddComponent<ScholaAgent>();
            agent.SetSensors(new[] { sensor });
            agent.SetActuators(new[] { actuator });

            m_Environment.SetAgent(agent);
        }

        [TearDown]
        public void TearDown()
        {
            if (m_Root != null)
                UnityEngine.Object.DestroyImmediate(m_Root);
        }

        [Test]
        public void Initialize_KeysAgentAsDefaultAgentId()
        {
            var definitions = m_Environment.AsTrainingEnvironment().Initialize();

            Assert.That(
                definitions.Keys,
                Is.EquivalentTo(new[] { SingleAgentAdapter.DefaultAgentId })
            );
        }

        [Test]
        public void Initialize_WithoutAgent_Throws()
        {
            var empty = new GameObject("EmptySingleAgentEnvironment");
            try
            {
                var environment = empty.AddComponent<SingleAgentEnvironment>();

                Assert.Throws<InvalidOperationException>(() =>
                    environment.AsTrainingEnvironment().Initialize()
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(empty);
            }
        }

        [Test]
        public void Reset_BeforeInitialize_Throws()
        {
            Assert.Throws<InvalidOperationException>(() =>
                m_Environment.AsTrainingEnvironment().Reset()
            );
        }

        [Test]
        public void Initialize_AgentWithoutSensors_Throws()
        {
            m_Environment.Agent.SetSensors(Array.Empty<ISensor>());

            Assert.Throws<InvalidOperationException>(() =>
                m_Environment.AsTrainingEnvironment().Initialize()
            );
        }

        [Test]
        public void Initialize_AgentWithoutActuators_Throws()
        {
            m_Environment.Agent.SetActuators(Array.Empty<IActuator>());

            Assert.Throws<InvalidOperationException>(() =>
                m_Environment.AsTrainingEnvironment().Initialize()
            );
        }

        [Test]
        public void ExternalSingleAgentAdapter_InvalidatesWhenSetAgentCalled()
        {
            var adapter = new SingleAgentAdapter(m_Environment);
            adapter.Initialize();

            var secondGo = new GameObject("SecondAgent");
            secondGo.transform.SetParent(m_Root.transform);
            var secondSensor = secondGo.AddComponent<PositionSensor>();
            secondSensor.ObservationKey = "second_position";
            var secondActuator = secondGo.AddComponent<TranslateActuator>();
            secondActuator.ActionKey = ScholaEnvironmentTestFixture.TranslateKey;
            secondGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            secondGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedEpisodeStatus>();
            var secondAgent = secondGo.AddComponent<ScholaAgent>();
            secondAgent.SetSensors(new[] { secondSensor });
            secondAgent.SetActuators(new[] { secondActuator });

            m_Environment.SetAgent(secondAgent);

            var action = new Dictionary<string, Point>
            {
                [SingleAgentAdapter.DefaultAgentId] = new DictPoint
                {
                    Points =
                    {
                        [ScholaEnvironmentTestFixture.TranslateKey] = new BoxPoint
                        {
                            Values = { 0f, 0f, 0f },
                        },
                    },
                },
            };
            Assert.Throws<InvalidOperationException>(() => adapter.Step(action));

            var definitions = adapter.Initialize();
            var obsSpace = (DictSpace)
                definitions[SingleAgentAdapter.DefaultAgentId].ObservationSpace;
            Assert.That(obsSpace.Spaces.ContainsKey("second_position"), Is.True);
        }

        [Test]
        public void SingleAgentApi_InitializeResetStep_WorksWithoutDictionaryBoilerplate()
        {
            var definition = m_Environment.Initialize();
            Assert.That(definition, Is.Not.Null);

            var initial = m_Environment.ResetEnvironment();
            var startPos = ScholaEnvironmentTestFixture.PositionFromObservations(
                initial.Observations
            );
            Assert.That(
                startPos.x,
                Is.EqualTo(ScholaEnvironmentTestFixture.StartPose.x)
                    .Within(ScholaEnvironmentTestFixture.Tolerance)
            );

            var action = new DictPoint
            {
                Points =
                {
                    [ScholaEnvironmentTestFixture.TranslateKey] = new BoxPoint
                    {
                        Values = { 0.5f, 0f, 0f },
                    },
                },
            };
            var state = m_Environment.Step(action);
            var movedPos = ScholaEnvironmentTestFixture.PositionFromObservations(
                state.Observations
            );
            Assert.That(
                movedPos.x,
                Is.EqualTo(ScholaEnvironmentTestFixture.StartPose.x + 0.5f)
                    .Within(ScholaEnvironmentTestFixture.Tolerance)
            );
        }

        [Test]
        public void Initialize_AutoCollectsSingleChildAgentWhenUnassigned()
        {
            m_Environment.SetAgent(null);

            var definitions = m_Environment.AsTrainingEnvironment().Initialize();

            Assert.That(
                definitions.Keys,
                Is.EquivalentTo(new[] { SingleAgentAdapter.DefaultAgentId })
            );
        }

        [Test]
        public void Initialize_MultipleChildAgentsWhenUnassigned_Throws()
        {
            m_Environment.SetAgent(null);
            var extraGo = new GameObject("ExtraAgent");
            extraGo.transform.SetParent(m_Root.transform);
            extraGo.AddComponent<ScholaAgent>();

            Assert.Throws<InvalidOperationException>(() =>
                m_Environment.AsTrainingEnvironment().Initialize()
            );
        }

        public sealed class RecordingSingleAgentEnvironment : SingleAgentEnvironment
        {
            public readonly List<string> Events = new List<string>();
            public int? LastSeed;
            public IReadOnlyDictionary<string, string> LastOptions;

            protected override void OnSeed(int seed)
            {
                LastSeed = seed;
                Events.Add("seed");
            }

            protected override void OnSetOptions(IReadOnlyDictionary<string, string> options)
            {
                LastOptions = options;
                Events.Add("options");
            }

            protected override void OnBeforeReset() => Events.Add("before_reset");

            protected override void OnAfterReset(
                IReadOnlyDictionary<string, InitialAgentState> states
            ) => Events.Add("after_reset");

            protected override void OnBeforeStep(IReadOnlyDictionary<string, Point> actions) =>
                Events.Add("before_step");

            protected override void OnAfterStep(IReadOnlyDictionary<string, AgentState> states) =>
                Events.Add("after_step");
        }

        [Test]
        public void Subclass_ReceivesLifecycleSeedAndOptionsCallbacks()
        {
            var customRoot = new GameObject("CustomSingleEnv");
            try
            {
                var customEnv = customRoot.AddComponent<RecordingSingleAgentEnvironment>();
                var agentGo = new GameObject("Agent");
                agentGo.transform.SetParent(customRoot.transform);
                var sensor = agentGo.AddComponent<PositionSensor>();
                sensor.ObservationKey = ScholaEnvironmentTestFixture.PositionKey;
                var actuator = agentGo.AddComponent<TranslateActuator>();
                actuator.ActionKey = ScholaEnvironmentTestFixture.TranslateKey;
                agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
                agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedEpisodeStatus>();
                var agent = agentGo.AddComponent<ScholaAgent>();
                agent.SetSensors(new[] { sensor });
                agent.SetActuators(new[] { actuator });
                customEnv.SetAgent(agent);

                customEnv.Initialize();
                customEnv.Seed(42);
                customEnv.SetOptions(new Dictionary<string, string> { ["mode"] = "hard" });
                customEnv.ResetEnvironment();
                customEnv.Step(
                    new DictPoint
                    {
                        Points =
                        {
                            [ScholaEnvironmentTestFixture.TranslateKey] = new BoxPoint
                            {
                                Values = { 0f, 0f, 0f },
                            },
                        },
                    }
                );

                Assert.That(customEnv.LastSeed, Is.EqualTo(42));
                Assert.That(customEnv.LastOptions["mode"], Is.EqualTo("hard"));
                Assert.That(
                    customEnv.Events,
                    Is.EqualTo(
                        new[]
                        {
                            "seed",
                            "options",
                            "before_reset",
                            "after_reset",
                            "before_step",
                            "after_step",
                        }
                    )
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(customRoot);
            }
        }
    }
}
