// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using AMD.Schola.Training;
using NUnit.Framework;
using UnityEngine;

namespace AMD.Schola.Tests.Training
{
    /// <summary>Runs the batch session against real two-agent Unity environments.</summary>
    public sealed class TrainingMultiAgentBatchTests
    {
        public sealed class Episode : MonoBehaviour, IReward, IEpisodeStatus
        {
            public bool Terminated,
                Truncated;
            public int Resets;

            public float ComputeReward() => transform.localPosition.x;

            public void GetStatus(out bool terminated, out bool truncated)
            {
                terminated = Terminated;
                truncated = Truncated;
            }

            // The unified environment resets a component that supplies both hooks once.
            public void OnEpisodeReset()
            {
                Resets++;
                Terminated = Truncated = false;
            }
        }

        GameObject m_Root;
        readonly ScholaAgent[,] m_Agents = new ScholaAgent[2, 2];
        readonly Episode[,] m_Episodes = new Episode[2, 2];

        [SetUp]
        public void SetUp() => m_Root = new GameObject("MultiAgentBatchReview");

        [TearDown]
        public void TearDown() => UnityEngine.Object.DestroyImmediate(m_Root);

        TrainingBatchSession Create(int mode)
        {
            var environments = new IScholaEnvironment[2];
            for (var env = 0; env < 2; env++)
            {
                var root = new GameObject($"Environment {env}");
                root.transform.SetParent(m_Root.transform);
                root.transform.localPosition = new Vector3(0, 0, env * 4);
                var component = root.AddComponent<MultiAgentEnvironment>();
                var agents = new List<KeyValuePair<string, ScholaAgent>>();
                for (var slot = 0; slot < 2; slot++)
                {
                    var go = new GameObject($"Agent {slot}");
                    go.transform.SetParent(root.transform);
                    go.transform.localPosition = new Vector3(0, 0, slot);
                    var sensor = go.AddComponent<PositionSensor>();
                    sensor.ObservationKey = "position";
                    var actuator = go.AddComponent<TranslateActuator>();
                    actuator.MaxDisplacement = 1;
                    var agent = go.AddComponent<ScholaAgent>();
                    agent.SetSensors(new[] { sensor });
                    agent.SetActuators(new[] { actuator });
                    m_Agents[env, slot] = agent;
                    m_Episodes[env, slot] = go.AddComponent<Episode>();
                    agents.Add(new KeyValuePair<string, ScholaAgent>(Id(slot), agent));
                }
                component.SetAgents(agents);
                environments[env] = component;
            }
            var batch = new TrainingBatchSession(environments);
            Good(batch, new TrainingRequest { command = "start", autoreset = mode });
            var definitions = Good(batch, new TrainingRequest { command = "definition" });
            foreach (var env in definitions.environments)
                Assert.That(
                    env.agents.Select(a => a.id),
                    Is.EquivalentTo(new[] { "agentA", "agentB" })
                );
            Good(
                batch,
                new TrainingRequest
                {
                    command = "reset",
                    environments = new[] { Entry(0), Entry(1) },
                }
            );
            return batch;
        }

        static string Id(int slot) => slot == 0 ? "agentA" : "agentB";

        static TrainingAgentAction Action(int slot, float x) =>
            new TrainingAgentAction
            {
                id = Id(slot),
                action = TrainingWire.EncodePoint(
                    new DictPoint
                    {
                        Points = { ["translate"] = new BoxPoint { Values = { x, 0, 0 } } },
                    }
                ),
            };

        static TrainingEnvironmentRequest Entry(int env, params TrainingAgentAction[] actions) =>
            new TrainingEnvironmentRequest { id = env, actions = actions };

        static TrainingRequest Step(TrainingEnvironmentRequest a, TrainingEnvironmentRequest b) =>
            new TrainingRequest { command = "step", environments = new[] { a, b } };

        static TrainingResponse Good(TrainingBatchSession batch, TrainingRequest request)
        {
            var response = batch.Handle(request);
            Assert.That(response.ok, Is.True, response.error);
            return response;
        }

        void X(int env, int slot, float expected) =>
            Assert.That(
                m_Agents[env, slot].transform.localPosition.x,
                Is.EqualTo(expected).Within(1e-5)
            );

        void AssertResetCount(int env, int expected)
        {
            for (var slot = 0; slot < 2; slot++)
            {
                Assert.That(m_Episodes[env, slot].Resets, Is.EqualTo(expected));
            }
        }

        [TestCase(0)]
        [TestCase(1)]
        [TestCase(2)]
        public void TwoTeams_KeepAgentIdentityPartialCompletionAndIndependentResets(int mode)
        {
            var batch = Create(mode);
            m_Episodes[0, 0].Terminated = true;
            var partial = Good(
                batch,
                Step(
                    Entry(0, Action(0, .25f), Action(1, .5f)),
                    Entry(1, Action(0, .1f), Action(1, .1f))
                )
            );
            Assert.That(partial.environments[0].hasInitial, Is.False);
            AssertResetCount(0, 1);
            AssertResetCount(1, 1);
            m_Episodes[0, 1].Truncated = true;
            var final = Good(
                batch,
                Step(Entry(0, Action(1, .25f)), Entry(1, Action(0, .1f), Action(1, .1f)))
            );
            Assert.That(
                final.environments[0].states.Single(a => a.id == "agentA").terminated,
                Is.True
            );
            Assert.That(
                final.environments[0].states.Single(a => a.id == "agentB").truncated,
                Is.True
            );
            Assert.That(final.environments[0].hasInitial, Is.EqualTo(mode == 0));
            Assert.That(final.environments[1].hasInitial, Is.False);
            X(1, 0, .2f);
            X(1, 1, .2f);
            var pending = mode == 0 ? Entry(0, Action(0, .1f), Action(1, .1f)) : Entry(0);
            Good(batch, Step(pending, Entry(1, Action(0, .1f), Action(1, .1f))));
            X(
                0,
                0,
                mode == 0 ? .1f
                    : mode == 1 ? 0
                    : .25f
            );
            X(
                0,
                1,
                mode == 0 ? .1f
                    : mode == 1 ? 0
                    : .75f
            );
            X(1, 0, .3f);
            X(1, 1, .3f);
            AssertResetCount(0, mode == 2 ? 1 : 2);
            AssertResetCount(1, 1);
        }

        [Test]
        public void InvalidActionInSecondTeam_LeavesAllFourAgentsUnmoved()
        {
            var batch = Create(0);
            TrainingLogAssert.ExpectException();
            var result = batch.Handle(
                Step(
                    Entry(0, Action(0, .1f), Action(1, .1f)),
                    Entry(1, Action(0, .1f), Action(1, 2))
                )
            );
            Assert.That(result.ok, Is.False);
            for (var env = 0; env < 2; env++)
            for (var slot = 0; slot < 2; slot++)
                X(env, slot, 0);
        }
    }
}
