// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using AMD.Schola;
using NUnit.Framework;
using UnityEngine;

namespace AMD.Schola.Tests.Environment
{
    /// <summary>
    /// US3 reward tests. Scripted IReward values must appear on the returned AgentState.
    /// </summary>
    public sealed class ScholaEnvironmentRewardTests
    {
        ScholaEnvironmentTestFixture m_Fixture;

        [SetUp]
        public void SetUp()
        {
            m_Fixture = ScholaEnvironmentTestFixture.Create();
        }

        [TearDown]
        public void TearDown()
        {
            m_Fixture?.Dispose();
        }

        [Test]
        public void Step_ScriptedReward_AppearsOnReturnedAgentState()
        {
            m_Fixture.Reward.Reward = 1.5f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(state, Is.Not.Null);
            Assert.That(state.Reward, Is.EqualTo(1.5f));
        }

        [Test]
        public void Step_RewardOnEnvironmentObject_IsUsedForALoneAgent()
        {
            UnityEngine.Object.DestroyImmediate(m_Fixture.Reward);
            var reward =
                m_Fixture.EnvGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            reward.Reward = 2f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(state.Reward, Is.EqualTo(2f));
        }

        [Test]
        public void Step_RewardOnASiblingOfALoneAgent_IsUsed()
        {
            UnityEngine.Object.DestroyImmediate(m_Fixture.Reward);
            var rules = new GameObject("Rules");
            rules.transform.SetParent(m_Fixture.EnvGo.transform);
            rules.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>().Reward = 2f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(state.Reward, Is.EqualTo(2f));
        }

        [Test]
        public void Step_TwoRewards_StayAssociatedWithCorrectSteps()
        {
            m_Fixture.Reward.Reward = 1.5f;
            var first = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            m_Fixture.Reward.Reward = 0.25f;
            var second = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(first.Reward, Is.EqualTo(1.5f), "First step must keep its own reward");
            Assert.That(
                second.Reward,
                Is.EqualTo(0.25f),
                "Second step must not bleed the first reward"
            );
        }

        [Test]
        public void Step_DisabledReward_IsSkippedInFavorOfEnabledReward()
        {
            m_Fixture.Reward.Reward = 99f;
            m_Fixture.Reward.enabled = false;
            var activeReward =
                m_Fixture.AgentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            activeReward.Reward = 3.5f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(state.Reward, Is.EqualTo(3.5f));
        }

        [Test]
        public void Step_LoneAgentFallback_DoesNotStealHookFromUnassignedAgent()
        {
            UnityEngine.Object.DestroyImmediate(m_Fixture.Reward);
            var otherAgentGo = new GameObject("UnassignedAgent");
            otherAgentGo.transform.SetParent(m_Fixture.EnvGo.transform);
            otherAgentGo.AddComponent<ScholaAgent>();
            otherAgentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>().Reward = 42f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(state.Reward, Is.EqualTo(0f));
        }

        [Test]
        public void Step_MultipleRewards_AreSummed()
        {
            m_Fixture.Reward.Reward = 1.5f;
            var bonus =
                m_Fixture.AgentGo.AddComponent<ScholaEnvironmentTestFixture.ScriptedReward>();
            bonus.Reward = 2.25f;

            var state = m_Fixture.Step(m_Fixture.TranslateAction(0.1f));

            Assert.That(
                state.Reward,
                Is.EqualTo(3.75f).Within(ScholaEnvironmentTestFixture.Tolerance)
            );
        }
    }
}
