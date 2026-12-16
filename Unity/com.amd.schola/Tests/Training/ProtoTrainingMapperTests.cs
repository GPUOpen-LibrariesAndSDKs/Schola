// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using AMD.Schola.Training;
using NUnit.Framework;

namespace AMD.Schola.Tests.Training
{
    public sealed class ProtoTrainingMapperTests
    {
        static TrainingAgentState AgentState(float value, bool terminated = false) =>
            new TrainingAgentState
            {
                id = "agent",
                observations = new[]
                {
                    new TrainingNode
                    {
                        kind = "box",
                        values = new[] { value },
                        shape = new[] { 1 },
                    },
                },
                reward = value,
                terminated = terminated,
            };

        [TestCase(false)]
        [TestCase(true)]
        public void SingleEnvironment_NullAndEmptyArraysMapToEnvironmentZero(bool empty)
        {
            var response = new TrainingResponse
            {
                environments = empty ? System.Array.Empty<TrainingEnvironmentResponse>() : null,
                agents = new[]
                {
                    new TrainingAgentDefinition
                    {
                        id = "agent",
                        observationSpace = new[]
                        {
                            new TrainingNode { kind = "discrete", high = 2 },
                        },
                        actionSpace = new[]
                        {
                            new TrainingNode { kind = "discrete", high = 2 },
                        },
                    },
                },
                states = new[] { AgentState(2, true) },
                hasInitial = true,
                initialStates = new[] { AgentState(0) },
            };
            Assert.That(
                ProtoTrainingMapper
                    .ToTrainingDefinition(response)
                    .EnvironmentDefinitions[0]
                    .AgentDefinitions["agent"]
                    .AgentType,
                Is.Empty
            );
            var state = ProtoTrainingMapper.ToTrainingState(response);
            Assert.That(state.TrainingState.EnvironmentStates, Has.Count.EqualTo(1));
            Assert.That(
                state.TrainingState.EnvironmentStates[0].AgentStates["agent"].Terminated,
                Is.True
            );
            Assert.That(
                state
                    .InitialState
                    .EnvironmentStates[0]
                    .AgentStates["agent"]
                    .Observations
                    .BoxPoint
                    .Values[0],
                Is.Zero
            );
            Assert.That(
                ProtoTrainingMapper
                    .ToInitialStateResponse(response)
                    .InitialState.EnvironmentStates[0]
                    .AgentStates["agent"]
                    .Observations.BoxPoint.Values[0],
                Is.EqualTo(2)
            );
        }

        [TestCase(0)]
        [TestCase(1)]
        public void Batch_MapsInitialStatesOnlyForTheEnvironmentThatReset(int resetId)
        {
            var entries = new TrainingEnvironmentResponse[2];
            for (var i = 0; i < 2; i++)
                entries[i] = new TrainingEnvironmentResponse
                {
                    id = i,
                    states = new[] { AgentState(i + 1, i == resetId) },
                    hasInitial = i == resetId,
                    initialStates = new[] { AgentState(0) },
                };
            var response = new TrainingResponse { environments = entries };
            var state = ProtoTrainingMapper.ToTrainingState(response);
            Assert.That(state.TrainingState.EnvironmentStates, Has.Count.EqualTo(2));
            Assert.That(state.InitialState.EnvironmentStates, Has.Count.EqualTo(1));
            Assert.That(state.InitialState.EnvironmentStates.ContainsKey(resetId), Is.True);
            Assert.That(
                state.TrainingState.EnvironmentStates[1].AgentStates["agent"].Reward,
                Is.EqualTo(2)
            );
            Assert.That(
                ProtoTrainingMapper.ToInitialStateResponse(response).InitialState.EnvironmentStates,
                Has.Count.EqualTo(2)
            );
        }

        [Test]
        public void Batch_RejectsOutOfOrderEnvironmentResponses()
        {
            Assert.Throws<System.ArgumentException>(() =>
                ProtoTrainingMapper.ToTrainingState(
                    new TrainingResponse
                    {
                        environments = new[] { new TrainingEnvironmentResponse { id = 1 } },
                    }
                )
            );
        }

        [Test]
        public void BoxPoint_RoundTripsThroughProto()
        {
            var original = new[]
            {
                new TrainingNode
                {
                    parent = -1,
                    kind = "box",
                    values = new[] { 1f, 2f, 3f },
                    shape = new[] { 3 },
                },
            };

            var proto = ProtoTrainingMapper.ToProtoPoint(original);
            var restored = ProtoTrainingMapper.FromProtoPoint(proto);

            Assert.That(restored, Has.Length.EqualTo(1));
            Assert.That(restored[0].kind, Is.EqualTo("box"));
            Assert.That(restored[0].values, Is.EqualTo(new[] { 1f, 2f, 3f }));
            Assert.That(restored[0].shape, Is.EqualTo(new[] { 3 }));
        }

        [Test]
        public void TrainingDefinition_MapsAgentSpaces()
        {
            var agents = new[]
            {
                new TrainingAgentDefinition
                {
                    id = "agent_0",
                    observationSpace = new[]
                    {
                        new TrainingNode
                        {
                            parent = -1,
                            kind = "box",
                            dimensions = new[]
                            {
                                new TrainingDimension
                                {
                                    hasLow = true,
                                    low = -1,
                                    hasHigh = true,
                                    high = 1,
                                },
                            },
                        },
                    },
                    actionSpace = new[]
                    {
                        new TrainingNode
                        {
                            parent = -1,
                            kind = "discrete",
                            high = 2,
                        },
                    },
                },
            };

            var definition = ProtoTrainingMapper.ToTrainingDefinition(agents);

            Assert.That(definition.EnvironmentDefinitions, Has.Count.EqualTo(1));
            Assert.That(
                definition.EnvironmentDefinitions[0].AgentDefinitions.ContainsKey("agent_0"),
                Is.True
            );
            var agent = definition.EnvironmentDefinitions[0].AgentDefinitions["agent_0"];
            Assert.That(agent.AgentType, Is.Empty);
            Assert.That(agent.ObsSpace.BoxSpace, Is.Not.Null);
            Assert.That(agent.ActionSpace.DiscreteSpace, Is.Not.Null);
            Assert.That(agent.ActionSpace.DiscreteSpace.High, Is.EqualTo(2));
        }

        [Test]
        public void TrainingDefinition_MultiAgentDefaultsAgentTypeToEmpty()
        {
            var dimension = new TrainingDimension
            {
                hasLow = true,
                low = -1,
                hasHigh = true,
                high = 1,
            };
            var scalarBox = new[]
            {
                new TrainingNode
                {
                    parent = -1,
                    kind = "box",
                    dimensions = new[] { dimension },
                },
            };
            var vectorBox = new[]
            {
                new TrainingNode
                {
                    parent = -1,
                    kind = "box",
                    dimensions = new[] { dimension, dimension },
                },
            };
            var agents = new[]
            {
                new TrainingAgentDefinition
                {
                    id = "agent_0",
                    observationSpace = scalarBox,
                    actionSpace = new[]
                    {
                        new TrainingNode
                        {
                            parent = -1,
                            kind = "discrete",
                            high = 2,
                        },
                    },
                },
                new TrainingAgentDefinition
                {
                    id = "agent_1",
                    observationSpace = vectorBox,
                    actionSpace = scalarBox,
                },
            };

            var definition = ProtoTrainingMapper.ToTrainingDefinition(agents);
            var mappedAgents = definition.EnvironmentDefinitions[0].AgentDefinitions;

            Assert.That(mappedAgents["agent_0"].AgentType, Is.Empty);
            Assert.That(mappedAgents["agent_1"].AgentType, Is.Empty);
        }

        [TestCase(null, "")]
        [TestCase("", "")]
        [TestCase(" \t ", "")]
        [TestCase(" Tagger ", "Tagger")]
        [TestCase("Runner", "Runner")]
        public void TrainingDefinition_NormalizesAndForwardsAgentType(
            string agentType,
            string expected
        )
        {
            var discrete = new[]
            {
                new TrainingNode { kind = "discrete", high = 2 },
            };
            var definition = ProtoTrainingMapper.ToTrainingDefinition(
                new[]
                {
                    new TrainingAgentDefinition
                    {
                        id = "agent",
                        agentType = agentType,
                        observationSpace = discrete,
                        actionSpace = discrete,
                    },
                }
            );

            Assert.That(
                definition.EnvironmentDefinitions[0].AgentDefinitions["agent"].AgentType,
                Is.EqualTo(expected)
            );
        }
    }
}
