// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Observation and action spaces a policy maps between.
    /// </summary>
    public sealed class InteractionDefinition
    {
        public Space ObservationSpace { get; set; }
        public Space ActionSpace { get; set; }

        /// <summary>Optional RLlib policy group. An empty value uses the agent's own policy.</summary>
        public string AgentType { get; set; } = "";

        public InteractionDefinition() { }

        public InteractionDefinition(Space observationSpace, Space actionSpace)
            : this(observationSpace, actionSpace, "") { }

        public InteractionDefinition(Space observationSpace, Space actionSpace, string agentType)
        {
            ObservationSpace = observationSpace;
            ActionSpace = actionSpace;
            AgentType = agentType ?? "";
        }
    }
}
