// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;

namespace AMD.Schola.Training
{
    /// <summary>
    /// Converts between Schola protobuf spaces/points and the flat TrainingWire trees
    /// used by <see cref="TrainingSession"/>.
    /// </summary>
    public static class ProtoTrainingMapper
    {
        public static global::Schola.Space ToProtoSpace(TrainingNode[] nodes) => DecodeSpace(nodes);

        public static global::Schola.Point ToProtoPoint(TrainingNode[] nodes) => DecodePoint(nodes);

        public static TrainingNode[] FromProtoPoint(global::Schola.Point point)
        {
            var nodes = new List<TrainingNode>();
            VisitPoint(point, nodes, -1, null, 0);
            return nodes.ToArray();
        }

        public static global::Schola.TrainingDefinition ToTrainingDefinition(
            TrainingAgentDefinition[] agents
        )
        {
            var definition = new global::Schola.TrainingDefinition();
            var environment = new global::Schola.EnvironmentDefinition();
            foreach (var agent in agents ?? Array.Empty<TrainingAgentDefinition>())
            {
                environment.AgentDefinitions[agent.id] = new global::Schola.AgentDefinition
                {
                    AgentType = agent.agentType?.Trim() ?? "",
                    ObsSpace = ToProtoSpace(agent.observationSpace),
                    ActionSpace = ToProtoSpace(agent.actionSpace),
                };
            }
            definition.EnvironmentDefinitions.Add(environment);
            return definition;
        }

        /// <summary>Preserves registration order, including the one-environment fallback.</summary>
        public static global::Schola.TrainingDefinition ToTrainingDefinition(
            TrainingResponse response
        )
        {
            var definition = new global::Schola.TrainingDefinition();
            foreach (var environment in Environments(response))
                definition.EnvironmentDefinitions.Add(
                    ToTrainingDefinition(environment.agents).EnvironmentDefinitions[0]
                );
            return definition;
        }

        static TrainingEnvironmentResponse[] Environments(TrainingResponse response)
        {
            if (response == null || !response.ok)
                throw new ArgumentException(response?.error ?? "Training request failed.");
            if (response.environments == null || response.environments.Length == 0)
                return new[]
                {
                    new TrainingEnvironmentResponse
                    {
                        id = 0,
                        agents = response.agents,
                        states = response.states,
                        hasInitial = response.hasInitial,
                        initialStates = response.initialStates,
                    },
                };
            for (var i = 0; i < response.environments.Length; i++)
                if (response.environments[i] == null || response.environments[i].id != i)
                    throw new ArgumentException("Environment ids must match registration order.");
            return response.environments;
        }

        public static global::Schola.State ToTrainingState(TrainingResponse response)
        {
            var state = new global::Schola.State
            {
                TrainingState = new global::Schola.TrainingState(),
            };
            foreach (var entry in Environments(response))
            {
                var environment = new global::Schola.EnvironmentState();
                foreach (var item in entry.states ?? Array.Empty<TrainingAgentState>())
                {
                    var agent = new global::Schola.AgentState
                    {
                        Observations = ToProtoPoint(item.observations),
                        Reward = item.reward,
                        Terminated = item.terminated,
                        Truncated = item.truncated,
                    };
                    CopyInfo(item.info, agent.Info);
                    environment.AgentStates[item.id] = agent;
                }
                state.TrainingState.EnvironmentStates.Add(environment);
                if (entry.hasInitial)
                {
                    state.InitialState ??= new global::Schola.InitialState();
                    state.InitialState.EnvironmentStates[entry.id] = ToInitialEnvironmentState(
                        entry.initialStates
                    );
                }
            }
            return state;
        }

        public static global::Schola.State ToInitialStateResponse(TrainingResponse response)
        {
            var state = new global::Schola.State
            {
                InitialState = new global::Schola.InitialState(),
            };
            foreach (var entry in Environments(response))
                state.InitialState.EnvironmentStates[entry.id] = ToInitialEnvironmentState(
                    entry.states
                );
            return state;
        }

        static global::Schola.InitialEnvironmentState ToInitialEnvironmentState(
            TrainingAgentState[] agents
        )
        {
            var environment = new global::Schola.InitialEnvironmentState();
            foreach (var item in agents ?? Array.Empty<TrainingAgentState>())
            {
                var agent = new global::Schola.InitialAgentState
                {
                    Observations = ToProtoPoint(item.observations),
                };
                CopyInfo(item.info, agent.Info);
                environment.AgentStates[item.id] = agent;
            }
            return environment;
        }

        static void CopyInfo(
            TrainingEntry[] entries,
            Google.Protobuf.Collections.MapField<string, string> target
        )
        {
            if (entries == null)
                return;
            foreach (var entry in entries)
                target[entry.key] = entry.value;
        }

        static global::Schola.Space DecodeSpace(TrainingNode[] nodes)
        {
            ValidateRoot(nodes);
            var values = new global::Schola.Space[nodes.Length];
            var children = new Dictionary<int, HashSet<string>>();
            for (var index = 0; index < nodes.Length; index++)
            {
                var node = nodes[index] ?? throw new ArgumentException("Null tree node.");
                var value = new global::Schola.Space();
                switch (node.kind)
                {
                    case "dict":
                        value.DictSpace = new global::Schola.DictSpace();
                        break;
                    case "box":
                        var box = new global::Schola.BoxSpace { Dtype = 0 };
                        var dimensions = node.dimensions ?? Array.Empty<TrainingDimension>();
                        foreach (var dim in Shape(node.shape, dimensions.Length))
                            box.ShapeDimensions.Add(dim);
                        foreach (var item in dimensions)
                        {
                            var dimension = new global::Schola.BoxSpace.Types.BoxSpaceDimension();
                            if (item.hasLow)
                                dimension.Low = item.low;
                            if (item.hasHigh)
                                dimension.High = item.high;
                            box.Dimensions.Add(dimension);
                        }
                        value.BoxSpace = box;
                        break;
                    case "discrete":
                        if (node.high <= 0)
                            throw new ArgumentException("Discrete space must have positive size.");
                        value.DiscreteSpace = new global::Schola.DiscreteSpace { High = node.high };
                        break;
                    case "multi_discrete":
                        if (
                            node.intValues == null
                            || node.intValues.Length == 0
                            || node.intValues.Any(n => n <= 0)
                        )
                            throw new ArgumentException(
                                "MultiDiscrete categories must be positive."
                            );
                        value.MultiDiscreteSpace = new global::Schola.MultiDiscreteSpace();
                        value.MultiDiscreteSpace.High.AddRange(node.intValues);
                        break;
                    case "multi_binary":
                        if (node.shape == null || node.shape.Length != 1 || node.shape[0] <= 0)
                            throw new ArgumentException("Invalid MultiBinary shape.");
                        value.MultiBinarySpace = new global::Schola.MultiBinarySpace
                        {
                            Shape = node.shape[0],
                        };
                        break;
                    default:
                        throw new ArgumentException($"Unsupported Unity type: {node.kind}");
                }
                values[index] = value;
                if (index > 0)
                    AttachChild(nodes, children, index, node);
            }
            for (var index = nodes.Length - 1; index > 0; index--)
            {
                var node = nodes[index];
                values[node.parent].DictSpace.Spaces[node.key] = values[index];
            }
            return values[0];
        }

        static global::Schola.Point DecodePoint(TrainingNode[] nodes)
        {
            ValidateRoot(nodes);
            var values = new global::Schola.Point[nodes.Length];
            var children = new Dictionary<int, HashSet<string>>();
            for (var index = 0; index < nodes.Length; index++)
            {
                var node = nodes[index] ?? throw new ArgumentException("Null tree node.");
                var value = new global::Schola.Point();
                switch (node.kind)
                {
                    case "dict":
                        value.DictPoint = new global::Schola.DictPoint();
                        break;
                    case "box":
                        var data = node.values ?? Array.Empty<float>();
                        if (data.Any(v => float.IsNaN(v) || float.IsInfinity(v)))
                            throw new ArgumentException("Non-finite Unity Box value.");
                        var box = new global::Schola.BoxPoint { Dtype = 0 };
                        box.Values.AddRange(data);
                        box.Shape.AddRange(Shape(node.shape, data.Length));
                        value.BoxPoint = box;
                        break;
                    case "discrete":
                        value.DiscretePoint = new global::Schola.DiscretePoint
                        {
                            Value = node.value,
                        };
                        break;
                    case "multi_discrete":
                        value.MultiDiscretePoint = new global::Schola.MultiDiscretePoint();
                        value.MultiDiscretePoint.Values.AddRange(
                            node.intValues
                                ?? throw new ArgumentException("Missing categorical values.")
                        );
                        break;
                    case "multi_binary":
                        var multi = new global::Schola.MultiBinaryPoint();
                        multi.Values.AddRange(node.boolValues ?? Array.Empty<bool>());
                        value.MultiBinaryPoint = multi;
                        break;
                    default:
                        throw new ArgumentException($"Unsupported Unity type: {node.kind}");
                }
                values[index] = value;
                if (index > 0)
                    AttachChild(nodes, children, index, node);
            }
            for (var index = nodes.Length - 1; index > 0; index--)
            {
                var node = nodes[index];
                values[node.parent].DictPoint.Values[node.key] = values[index];
            }
            return values[0];
        }

        static void VisitPoint(
            global::Schola.Point point,
            List<TrainingNode> nodes,
            int parent,
            string key,
            int depth
        )
        {
            if (point == null)
                throw new ArgumentException("Null protobuf point.");
            if (depth > 32 || nodes.Count >= 10000)
                throw new ArgumentException("Action tree is too deep or too large.");
            var node = new TrainingNode { parent = parent, key = key };
            var index = nodes.Count;
            nodes.Add(node);
            switch (point.PointCase)
            {
                case global::Schola.Point.PointOneofCase.DictPoint:
                    node.kind = "dict";
                    foreach (
                        var child in point.DictPoint.Values.OrderBy(
                            x => x.Key,
                            StringComparer.Ordinal
                        )
                    )
                        VisitPoint(child.Value, nodes, index, child.Key, depth + 1);
                    break;
                case global::Schola.Point.PointOneofCase.BoxPoint:
                    if (point.BoxPoint.Dtype != 0)
                        throw new ArgumentException("Unity Box actions require FLOAT32.");
                    var data = point.BoxPoint.Values.ToArray();
                    if (data.Any(v => float.IsNaN(v) || float.IsInfinity(v)))
                        throw new ArgumentException("Actions must be finite.");
                    node.kind = "box";
                    node.values = data;
                    node.shape = point.BoxPoint.Shape.ToArray();
                    if (node.shape.Length == 0)
                        node.shape = new[] { data.Length };
                    break;
                case global::Schola.Point.PointOneofCase.DiscretePoint:
                    node.kind = "discrete";
                    node.value = point.DiscretePoint.Value;
                    break;
                case global::Schola.Point.PointOneofCase.MultiDiscretePoint:
                    node.kind = "multi_discrete";
                    node.intValues = point.MultiDiscretePoint.Values.ToArray();
                    break;
                case global::Schola.Point.PointOneofCase.MultiBinaryPoint:
                    node.kind = "multi_binary";
                    node.boolValues = point.MultiBinaryPoint.Values.ToArray();
                    break;
                default:
                    throw new ArgumentException(
                        $"Unsupported Unity action type: {point.PointCase}"
                    );
            }
        }

        static void ValidateRoot(TrainingNode[] nodes)
        {
            if (nodes == null || nodes.Length == 0 || nodes.Length > 10000 || nodes[0].parent != -1)
                throw new ArgumentException("Invalid Unity value tree.");
        }

        static void AttachChild(
            TrainingNode[] nodes,
            Dictionary<int, HashSet<string>> children,
            int index,
            TrainingNode node
        )
        {
            if (node.parent < 0 || node.parent >= index)
                throw new ArgumentException("Invalid Unity tree parent.");
            if (nodes[node.parent].kind != "dict")
                throw new ArgumentException("Unity tree parent must be a Dict.");
            if (node.key == null)
                throw new ArgumentException("Invalid or duplicate Unity key.");
            if (!children.TryGetValue(node.parent, out var keys))
            {
                keys = new HashSet<string>(StringComparer.Ordinal);
                children[node.parent] = keys;
            }
            if (!keys.Add(node.key))
                throw new ArgumentException("Invalid or duplicate Unity key.");
        }

        static int[] Shape(int[] shape, int length) =>
            shape != null && shape.Length > 0 ? shape : new[] { length };
    }
}
