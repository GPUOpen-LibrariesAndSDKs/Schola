// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text.RegularExpressions;
using AMD.Schola;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Environment
{
    /// <summary>
    /// <see cref="MultiAgentEnvironment"/> with two agents: agent-id maps, independent rewards and
    /// episode flags, agent ids and discovery, and rejection of an action map that does not
    /// match the registered agents.
    /// </summary>
    public sealed class ScholaEnvironmentMultiAgentTests
    {
        const string AgentAId = "agentA";
        const string AgentBId = "agentB";
        static readonly Vector3 StartA = new Vector3(1f, 2f, 3f);
        static readonly Vector3 StartB = new Vector3(4f, 5f, 6f);

        GameObject m_Root;
        MultiAgentEnvironment m_Environment;
        ScholaAgent m_AgentA;
        ScholaAgent m_AgentB;
        ScholaEnvironmentTestFixture.ScriptedReward m_RewardA;
        ScholaEnvironmentTestFixture.ScriptedReward m_RewardB;
        ScholaEnvironmentTestFixture.ScriptedEpisodeStatus m_StatusA;
        ScholaEnvironmentTestFixture.ScriptedEpisodeStatus m_StatusB;

        [SetUp]
        public void SetUp()
        {
            m_Root = new GameObject("MultiAgentEnvironment");
            m_Environment = m_Root.AddComponent<MultiAgentEnvironment>();
            m_AgentA = CreateAgent("AgentA", StartA, out m_RewardA, out m_StatusA);
            m_AgentB = CreateAgent("AgentB", StartB, out m_RewardB, out m_StatusB);
            m_Environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>(AgentAId, m_AgentA),
                    new KeyValuePair<string, ScholaAgent>(AgentBId, m_AgentB),
                }
            );
        }

        [TearDown]
        public void TearDown()
        {
            if (m_Root != null)
            {
                UnityEngine.Object.DestroyImmediate(m_Root);
            }
        }

        [Test]
        public void Initialize_ReturnsOneDefinitionPerAgentId()
        {
            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { AgentAId, AgentBId }));
            AssertSpace(definitions[AgentAId]);
            AssertSpace(definitions[AgentBId]);
        }

        [Test]
        public void AddAgent_AssignsOptionalPolicyGroup()
        {
            m_Environment.ClearAgents();
            m_Environment.AddAgent(AgentAId, m_AgentA, " Tagger ");
            m_Environment.AddAgent(AgentBId, m_AgentB);

            var definitions = m_Environment.Initialize();
            Assert.That(definitions[AgentAId].AgentType, Is.EqualTo("Tagger"));
            Assert.That(definitions[AgentBId].AgentType, Is.Empty);
        }

        [Test]
        public void SetAgent_CanInsertUpdateAndClearPolicyGroup()
        {
            m_Environment.ClearAgents();
            m_Environment.SetAgent(AgentAId, m_AgentA, "Tagger");
            Assert.That(m_Environment.Initialize()[AgentAId].AgentType, Is.EqualTo("Tagger"));

            m_Environment.SetAgent(AgentAId, m_AgentB, "Runner");
            Assert.That(m_Environment.Initialize()[AgentAId].AgentType, Is.EqualTo("Runner"));

            m_Environment.SetAgent(AgentAId, m_AgentA, null);
            Assert.That(m_Environment.Initialize()[AgentAId].AgentType, Is.Empty);
        }

        [Test]
        public void Step_AppliesEachAgentActionAndKeepsRewardAndStatusIndependent()
        {
            m_Environment.Initialize();
            m_RewardA.Reward = 1.5f;
            m_RewardB.Reward = -0.25f;
            m_StatusA.Terminated = true;
            m_StatusB.Truncated = true;

            var states = m_Environment.Step(MoveBoth());

            Assert.That(states[AgentAId].Reward, Is.EqualTo(1.5f));
            Assert.That(states[AgentAId].Terminated, Is.True);
            Assert.That(states[AgentAId].Truncated, Is.False);
            Assert.That(states[AgentBId].Reward, Is.EqualTo(-0.25f));
            Assert.That(states[AgentBId].Terminated, Is.False);
            Assert.That(states[AgentBId].Truncated, Is.True);
            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    states[AgentAId].Observations
                ),
                StartA + new Vector3(0.4f, 0f, 0f)
            );
            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    states[AgentBId].Observations
                ),
                StartB + new Vector3(0f, 0.7f, 0f)
            );
        }

        [Test]
        public void Reset_RestoresBothPosesAndReturnsInitialStates()
        {
            m_Environment.Initialize();
            m_Environment.Step(MoveBoth());
            m_StatusA.Terminated = true;

            var initial = m_Environment.ResetEnvironment();

            Assert.That(initial[AgentAId], Is.InstanceOf<InitialAgentState>());
            Assert.That(initial[AgentAId], Is.Not.InstanceOf<AgentState>());
            Assert.That(initial[AgentBId], Is.InstanceOf<InitialAgentState>());
            Assert.That(initial[AgentBId], Is.Not.InstanceOf<AgentState>());
            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    initial[AgentAId].Observations
                ),
                StartA
            );
            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    initial[AgentBId].Observations
                ),
                StartB
            );
            Assert.That(m_StatusA.Terminated, Is.False);
        }

        [Test]
        public void Reset_BeforeInitialize_Throws()
        {
            Assert.Throws<InvalidOperationException>(() => m_Environment.ResetEnvironment());
            Assert.Throws<InvalidOperationException>(() =>
                m_Environment.AsTrainingEnvironment().Reset()
            );
        }

        [Test]
        public void MultiAgentEnvironment_HasNoUnityResetMessage()
        {
            var unityReset = typeof(MultiAgentEnvironment).GetMethod(
                "Reset",
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
            );

            Assert.That(unityReset, Is.Null);
        }

        [Test]
        public void Step_BeforeInitialize_Throws()
        {
            Assert.Throws<InvalidOperationException>(() => m_Environment.Step(MoveBoth()));
        }

        [Test]
        public void Step_OnlyStepsAgentsWithAnAction()
        {
            UnityEngine.Object.DestroyImmediate(m_RewardB);
            var countingReward = m_AgentB.gameObject.AddComponent<CountingReward>();
            m_Environment.Initialize();

            var states = m_Environment.Step(
                new Dictionary<string, Point> { [AgentAId] = Translate(0.4f) }
            );

            Assert.That(states.Keys, Is.EquivalentTo(new[] { AgentAId }));
            AssertPosition(m_AgentA.transform.position, StartA + new Vector3(0.4f, 0f, 0f));
            AssertPosition(m_AgentB.transform.position, StartB);
            Assert.That(countingReward.Calls, Is.Zero);
        }

        [Test]
        public void Step_UnknownAgentId_DoesNotMoveAnyAgent()
        {
            AssertActionMapRejected(
                new Dictionary<string, Point>
                {
                    [AgentAId] = Translate(1f),
                    [AgentBId] = Translate(1f),
                    ["other"] = Translate(1f),
                }
            );
        }

        [Test]
        public void Step_NullAction_DoesNotMoveAnyAgent()
        {
            AssertActionMapRejected(
                new Dictionary<string, Point> { [AgentAId] = Translate(1f), [AgentBId] = null }
            );
        }

        [Test]
        public void Step_NullActionMap_Throws()
        {
            m_Environment.Initialize();

            Assert.Throws<ArgumentNullException>(() => m_Environment.Step(null));
        }

        [Test]
        public void Step_ObservationsAreTakenAfterEveryAgentActs()
        {
            var sharedActuator = m_AgentA.GetComponent<TranslateActuator>();
            m_AgentB.SetActuators(new[] { sharedActuator });
            m_Environment.Initialize();

            var states = m_Environment.Step(MoveBoth());

            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    states[AgentAId].Observations
                ),
                StartA + new Vector3(0.4f, 0.7f, 0f)
            );
            AssertPosition(
                ScholaEnvironmentTestFixture.PositionFromObservations(
                    states[AgentBId].Observations
                ),
                StartB
            );
        }

        [Test]
        public void Step_MalformedAction_DoesNotMoveAnyAgent()
        {
            var malformed = new DictPoint
            {
                Points =
                {
                    [ScholaEnvironmentTestFixture.TranslateKey] = new BoxPoint { Values = { 1f } },
                },
            };

            AssertActionMapRejected(
                new Dictionary<string, Point> { [AgentAId] = Translate(1f), [AgentBId] = malformed }
            );
        }

        [Test]
        public void Step_UsesRewardOnAgentDescendant()
        {
            UnityEngine.Object.DestroyImmediate(m_RewardA);
            var rewardGo = new GameObject("RewardChild");
            rewardGo.transform.SetParent(m_AgentA.transform);
            var childReward = rewardGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            childReward.Reward = 3f;
            m_Environment.Initialize();

            var states = m_Environment.Step(ZeroActions());

            Assert.That(states[AgentAId].Reward, Is.EqualTo(3f));
            Assert.That(states[AgentBId].Reward, Is.EqualTo(0f));
        }

        [Test]
        public void Step_NestedAgentDoesNotShareRewardWithParent()
        {
            UnityEngine.Object.DestroyImmediate(m_RewardA);
            m_AgentB.transform.SetParent(m_AgentA.transform);
            m_RewardB.Reward = 4f;
            LogAssert.Expect(
                LogType.Warning,
                new Regex($"agent '{AgentAId}' has no {nameof(IReward)}")
            );
            m_Environment.Initialize();

            var states = m_Environment.Step(ZeroActions());

            Assert.That(states[AgentAId].Reward, Is.EqualTo(0f));
            Assert.That(states[AgentBId].Reward, Is.EqualTo(4f));
        }

        [Test]
        public void Step_RewardOnEnvironmentObject_IsIgnoredWithSeveralAgents()
        {
            UnityEngine.Object.DestroyImmediate(m_RewardA);
            m_Root.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>().Reward = 5f;
            LogAssert.Expect(LogType.Warning, new Regex("Put them on each agent instead"));
            LogAssert.Expect(
                LogType.Warning,
                new Regex($"agent '{AgentAId}' has no {nameof(IReward)}")
            );
            m_Environment.Initialize();

            var states = m_Environment.Step(ZeroActions());

            Assert.That(states[AgentAId].Reward, Is.EqualTo(0f));
        }

        [Test]
        public void Initialize_AgentWithoutEpisodeStatus_Warns()
        {
            UnityEngine.Object.DestroyImmediate(m_StatusA);
            LogAssert.Expect(
                LogType.Warning,
                new Regex($"agent '{AgentAId}' has no {nameof(IEpisodeStatus)}")
            );

            m_Environment.Initialize();
        }

        [Test]
        public void Initialize_BlankIds_UseGameObjectNames()
        {
            m_Environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>(" ", m_AgentA),
                    new KeyValuePair<string, ScholaAgent>(null, m_AgentB),
                }
            );

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA", "AgentB" }));
        }

        [Test]
        public void Initialize_OneBlankId_UsesGameObjectNameNotSingleAgent()
        {
            m_Environment.SetAgents(
                new[] { new KeyValuePair<string, ScholaAgent>(null, m_AgentA) }
            );

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA" }));
            Assert.That(definitions.Keys, Does.Not.Contain(SingleAgentAdapter.DefaultAgentId));
        }

        [Test]
        public void Initialize_AddingSecondAgent_DoesNotRenameFirstKey()
        {
            m_Environment.SetAgents(
                new[] { new KeyValuePair<string, ScholaAgent>(null, m_AgentA) }
            );
            var firstInit = m_Environment.Initialize();
            Assert.That(firstInit.Keys, Is.EquivalentTo(new[] { "AgentA" }));

            m_Environment.AddAgent(AgentBId, m_AgentB);
            var secondInit = m_Environment.Initialize();

            Assert.That(secondInit.Keys, Is.EquivalentTo(new[] { "AgentA", AgentBId }));
            Assert.That(secondInit.ContainsKey("AgentA"), Is.True);
        }

        [Test]
        public void RemoveAgent_BlankSlot_MatchesResolvedGameObjectName()
        {
            m_Environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>("", m_AgentA),
                    new KeyValuePair<string, ScholaAgent>(" ", m_AgentB),
                }
            );

            Assert.That(m_Environment.RemoveAgent("AgentA"), Is.True);
            Assert.That(m_Environment.RemoveAgent("AgentA"), Is.False);

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentB" }));
        }

        [Test]
        public void SetAgent_BlankSlot_MatchesResolvedGameObjectNameAndReplaces()
        {
            m_Environment.ClearAgents();
            m_Environment.AddAgent(null, m_AgentA, "Tagger");
            m_Environment.SetAgent("AgentA", m_AgentB);

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentB" }));
            Assert.That(definitions.ContainsKey("AgentA"), Is.False);
            Assert.That(definitions["AgentB"].AgentType, Is.EqualTo("Tagger"));
        }

        [Test]
        public void Initialize_NoAgentsAssigned_UsesAgentsUnderTheEnvironment()
        {
            m_Environment.SetAgents(new KeyValuePair<string, ScholaAgent>[0]);

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA", "AgentB" }));
            Assert.That(definitions["AgentA"].AgentType, Is.Empty);
            Assert.That(definitions["AgentB"].AgentType, Is.Empty);
        }

        [Test]
        public void Initialize_NoAgentAnywhere_Throws()
        {
            var empty = new GameObject("EmptyEnvironment");
            try
            {
                var environment = empty.AddComponent<MultiAgentEnvironment>();

                Assert.Throws<InvalidOperationException>(() => environment.Initialize());
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(empty);
            }
        }

        [Test]
        public void Initialize_DuplicateAgentId_Throws()
        {
            m_Environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>(AgentAId, m_AgentA),
                    new KeyValuePair<string, ScholaAgent>(AgentAId, m_AgentB),
                }
            );

            Assert.Throws<InvalidOperationException>(() => m_Environment.Initialize());
        }

        [Test]
        public void Initialize_NullAgent_Throws()
        {
            m_Environment.SetAgents(
                new[] { new KeyValuePair<string, ScholaAgent>(AgentAId, null) }
            );

            Assert.Throws<InvalidOperationException>(() => m_Environment.Initialize());
        }

        [Test]
        public void Initialize_SameAgentRegisteredTwice_Throws()
        {
            m_Environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>(AgentAId, m_AgentA),
                    new KeyValuePair<string, ScholaAgent>(AgentBId, m_AgentA),
                }
            );

            Assert.Throws<InvalidOperationException>(() => m_Environment.Initialize());
        }

        [Test]
        public void SetAgent_BlankId_DoesNotOverwriteExistingBlankSlot()
        {
            m_Environment.SetAgents(new[] { new KeyValuePair<string, ScholaAgent>("", m_AgentA) });

            m_Environment.SetAgent("", m_AgentB);

            var definitions = m_Environment.Initialize();
            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA", "AgentB" }));
        }

        [Test]
        public void RemoveAgent_BlankId_ReturnsFalseAndLeavesBlankSlotsIntact()
        {
            m_Environment.SetAgents(new[] { new KeyValuePair<string, ScholaAgent>("", m_AgentA) });

            Assert.That(m_Environment.RemoveAgent(""), Is.False);
            Assert.That(m_Environment.RemoveAgent(" "), Is.False);
            Assert.That(m_Environment.RemoveAgent(null), Is.False);

            var definitions = m_Environment.Initialize();
            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA" }));
        }

        [Test]
        public void Initialize_BlankAgentNameWithBlankId_Throws()
        {
            m_AgentA.gameObject.name = "   ";
            m_Environment.SetAgents(
                new[] { new KeyValuePair<string, ScholaAgent>(null, m_AgentA) }
            );

            Assert.Throws<InvalidOperationException>(() => m_Environment.Initialize());
        }

        [Test]
        public void Initialize_AutoCollect_StopsAtNestedEnvironment()
        {
            var nestedRoot = new GameObject("NestedEnvironment");
            nestedRoot.transform.SetParent(m_Root.transform);
            nestedRoot.AddComponent<SingleAgentEnvironment>();
            var nestedAgent = CreateAgent("NestedAgent", Vector3.zero, out _, out _);
            nestedAgent.transform.SetParent(nestedRoot.transform);
            m_Environment.ClearAgents();

            var definitions = m_Environment.Initialize();

            Assert.That(definitions.Keys, Is.EquivalentTo(new[] { "AgentA", "AgentB" }));
        }

        [Test]
        public void Step_DestroyedAgent_ThrowsInvalidOperationExceptionWithoutMovingOthers()
        {
            m_Environment.Initialize();
            var beforeA = m_AgentA.transform.position;
            UnityEngine.Object.DestroyImmediate(m_AgentB);

            Assert.Throws<InvalidOperationException>(() => m_Environment.Step(MoveBoth()));
            AssertPosition(m_AgentA.transform.position, beforeA);
        }

        [Test]
        public void Step_AllHooksRunBeforeAnyAgentObserves()
        {
            var sharedTarget = new GameObject("SharedTarget");
            sharedTarget.transform.SetParent(m_Root.transform);
            sharedTarget.transform.position = Vector3.zero;

            var targetSensor = sharedTarget.AddComponent<PositionSensor>();
            targetSensor.ObservationKey = "shared_target";
            m_AgentA.SetSensors(
                new ISensor[] { m_AgentA.GetComponent<PositionSensor>(), targetSensor }
            );

            UnityEngine.Object.DestroyImmediate(m_RewardB);
            var mutatingReward = m_AgentB.gameObject.AddComponent<MutatingReward>();
            mutatingReward.Target = sharedTarget.transform;
            mutatingReward.NewPosition = new Vector3(9f, 0f, 0f);

            m_Environment.Initialize();

            var states = m_Environment.Step(ZeroActions());

            var obsA = (DictPoint)states[AgentAId].Observations;
            var targetBox = (BoxPoint)obsA.Points["shared_target"];
            Assert.That(
                targetBox.Values[0],
                Is.EqualTo(9f).Within(ScholaEnvironmentTestFixture.Tolerance)
            );
        }

        /// <summary>Test-only <see cref="IReward"/> that mutates a transform during ComputeReward.</summary>
        public sealed class MutatingReward : MonoBehaviour, IReward
        {
            public Transform Target;
            public Vector3 NewPosition;

            public void OnEpisodeReset() { }

            public float ComputeReward()
            {
                Target.position = NewPosition;
                return 0f;
            }
        }

        public sealed class EnvironmentTaskHooks
            : MonoBehaviour,
                IAgentReward,
                IAgentEpisodeStatus,
                IEnvironmentStepHook,
                ISeedable,
                IEnvironmentOptions,
                IAgentInfoProvider
        {
            public int Resets;
            public int StepHooks;
            public int? SeedReceived;
            public IReadOnlyDictionary<string, string> OptionsReceived;

            public void OnSeed(int seed) => SeedReceived = seed;

            public void OnSetOptions(IReadOnlyDictionary<string, string> options) =>
                OptionsReceived = options;

            public void OnEpisodeReset() => Resets++;

            public void OnAfterActions() => StepHooks++;

            public float ComputeReward(string agentId, ScholaAgent agent) =>
                agentId == AgentAId ? 1.25f : -0.5f;

            public void GetStatus(
                string agentId,
                ScholaAgent agent,
                out bool terminated,
                out bool truncated
            )
            {
                terminated = agentId == AgentAId;
                truncated = agentId == AgentBId;
            }

            public void CollectInfo(
                string agentId,
                ScholaAgent agent,
                IDictionary<string, string> info
            )
            {
                info["owner"] = agentId;
            }
        }

        public sealed class ResettableSensor : MonoBehaviour, ISensor, IEpisodeResettable
        {
            public int Resets;
            public string ObservationKey => ScholaEnvironmentTestFixture.PositionKey;

            public void InitSensor() { }

            public void OnEpisodeReset() => Resets++;

            public Space GetObservationSpace() =>
                new BoxSpace { Dimensions = { new BoxSpaceDimension() } };

            public Point CollectObservations() => new BoxPoint { Values = { Resets } };
        }

        public sealed class ResettableActuator : MonoBehaviour, IActuator, IEpisodeResettable
        {
            public int Resets;
            public string ActionKey => ScholaEnvironmentTestFixture.TranslateKey;

            public void InitActuator() { }

            public void OnEpisodeReset() => Resets++;

            public Space GetActionSpace() =>
                new BoxSpace { Dimensions = { new BoxSpaceDimension() } };

            public void ValidateAction(Point action) { }

            public void TakeAction(Point action) { }
        }

        [Test]
        public void Agents_ReturnsRegisteredSlotsInOrder()
        {
            var slots = m_Environment.Agents;

            Assert.That(slots, Has.Count.EqualTo(2));
            Assert.That(slots[0].Key, Is.EqualTo(AgentAId));
            Assert.That(slots[0].Value, Is.SameAs(m_AgentA));
            Assert.That(slots[1].Key, Is.EqualTo(AgentBId));
            Assert.That(slots[1].Value, Is.SameAs(m_AgentB));
        }

        [Test]
        public void EnvironmentLevelHooks_HandleRewardsStatusStepSeedOptionsAndInfo()
        {
            UnityEngine.Object.DestroyImmediate(m_RewardA);
            UnityEngine.Object.DestroyImmediate(m_RewardB);
            UnityEngine.Object.DestroyImmediate(m_StatusA);
            UnityEngine.Object.DestroyImmediate(m_StatusB);
            var hooks = m_Root.AddComponent<EnvironmentTaskHooks>();

            m_Environment.Initialize();
            m_Environment.Seed(99);
            m_Environment.SetOptions(new Dictionary<string, string> { ["stage"] = "2" });

            var initial = m_Environment.ResetEnvironment();
            Assert.That(hooks.SeedReceived, Is.EqualTo(99));
            Assert.That(hooks.OptionsReceived["stage"], Is.EqualTo("2"));
            Assert.That(hooks.Resets, Is.EqualTo(1));
            Assert.That(initial[AgentAId].Info["owner"], Is.EqualTo(AgentAId));
            Assert.That(initial[AgentBId].Info["owner"], Is.EqualTo(AgentBId));

            var states = m_Environment.Step(MoveBoth());
            Assert.That(hooks.StepHooks, Is.EqualTo(1));
            Assert.That(states[AgentAId].Reward, Is.EqualTo(1.25f));
            Assert.That(states[AgentAId].Terminated, Is.True);
            Assert.That(states[AgentAId].Truncated, Is.False);
            Assert.That(states[AgentAId].Info["owner"], Is.EqualTo(AgentAId));
            Assert.That(states[AgentBId].Reward, Is.EqualTo(-0.5f));
            Assert.That(states[AgentBId].Terminated, Is.False);
            Assert.That(states[AgentBId].Truncated, Is.True);
            Assert.That(states[AgentBId].Info["owner"], Is.EqualTo(AgentBId));
        }

        [Test]
        public void Reset_NotifiesResettableSensorAndActuator()
        {
            var sensor = m_AgentA.gameObject.AddComponent<ResettableSensor>();
            var actuator = m_AgentA.gameObject.AddComponent<ResettableActuator>();
            m_AgentA.SetSensors(new ISensor[] { sensor });
            m_AgentA.SetActuators(new IActuator[] { actuator });
            m_Environment.Initialize();

            var initial = m_Environment.ResetEnvironment();

            Assert.That(sensor.Resets, Is.EqualTo(1));
            Assert.That(actuator.Resets, Is.EqualTo(1));
            var obs = (DictPoint)initial[AgentAId].Observations;
            Assert.That(((BoxPoint)obs.Points[sensor.ObservationKey]).Values[0], Is.EqualTo(1f));
        }

        /// <summary>Test-only <see cref="IReward"/> that counts how often it is asked.</summary>
        public sealed class CountingReward : MonoBehaviour, IReward
        {
            public float Reward;
            public int Calls;

            public void OnEpisodeReset() { }

            public float ComputeReward()
            {
                Calls++;
                return Reward;
            }
        }

        Dictionary<string, Point> ZeroActions()
        {
            return new Dictionary<string, Point>
            {
                [AgentAId] = Translate(0f),
                [AgentBId] = Translate(0f),
            };
        }

        Dictionary<string, Point> MoveBoth()
        {
            return new Dictionary<string, Point>
            {
                [AgentAId] = Translate(0.4f),
                [AgentBId] = Translate(0f, 0.7f),
            };
        }

        void AssertActionMapRejected(IReadOnlyDictionary<string, Point> actions)
        {
            m_Environment.Initialize();
            var beforeA = m_AgentA.transform.position;
            var beforeB = m_AgentB.transform.position;

            Assert.Throws<ArgumentException>(() => m_Environment.Step(actions));

            AssertPosition(m_AgentA.transform.position, beforeA);
            AssertPosition(m_AgentB.transform.position, beforeB);
        }

        ScholaAgent CreateAgent(
            string name,
            Vector3 localPosition,
            out ScholaEnvironmentTestFixture.ScriptedReward reward,
            out ScholaEnvironmentTestFixture.ScriptedEpisodeStatus status
        )
        {
            var agentGo = new GameObject(name);
            agentGo.transform.SetParent(m_Root.transform);
            agentGo.transform.localPosition = localPosition;
            agentGo.transform.localRotation = Quaternion.identity;
            agentGo.transform.localScale = Vector3.one;

            var sensor = agentGo.AddComponent<PositionSensor>();
            sensor.ObservationKey = ScholaEnvironmentTestFixture.PositionKey;
            var actuator = agentGo.AddComponent<TranslateActuator>();
            actuator.ActionKey = ScholaEnvironmentTestFixture.TranslateKey;
            reward = agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            status = agentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedEpisodeStatus>();

            var agent = agentGo.AddComponent<ScholaAgent>();
            agent.SetSensors(new[] { sensor });
            agent.SetActuators(new[] { actuator });
            return agent;
        }

        static DictPoint Translate(float dx, float dy = 0f, float dz = 0f)
        {
            return new DictPoint
            {
                Points =
                {
                    [ScholaEnvironmentTestFixture.TranslateKey] = new BoxPoint
                    {
                        Values = { dx, dy, dz },
                    },
                },
            };
        }

        static void AssertSpace(InteractionDefinition definition)
        {
            var observationSpace = definition.ObservationSpace as DictSpace;
            Assert.That(observationSpace, Is.Not.Null);
            Assert.That(
                observationSpace.Spaces.ContainsKey(ScholaEnvironmentTestFixture.PositionKey),
                Is.True
            );

            var actionSpace = definition.ActionSpace as DictSpace;
            Assert.That(actionSpace, Is.Not.Null);
            Assert.That(
                actionSpace.Spaces.ContainsKey(ScholaEnvironmentTestFixture.TranslateKey),
                Is.True
            );
        }

        static void AssertPosition(Vector3 actual, Vector3 expected)
        {
            Assert.That(
                actual.x,
                Is.EqualTo(expected.x).Within(ScholaEnvironmentTestFixture.Tolerance)
            );
            Assert.That(
                actual.y,
                Is.EqualTo(expected.y).Within(ScholaEnvironmentTestFixture.Tolerance)
            );
            Assert.That(
                actual.z,
                Is.EqualTo(expected.z).Within(ScholaEnvironmentTestFixture.Tolerance)
            );
        }
    }
}
