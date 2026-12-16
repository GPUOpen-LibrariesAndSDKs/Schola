// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Environment-level per-agent reward hook. Unlike <see cref="IReward"/>, receives the
    /// agent id and component so a single component on the environment root can score every
    /// agent in a <see cref="MultiAgentEnvironment"/>.
    /// </summary>
    public interface IAgentReward
    {
        /// <summary>
        /// Clears per-episode reward state. Called once per <see cref="IScholaEnvironment.Reset"/>
        /// after restoring snapshot poses and before collecting initial observations.
        /// </summary>
        void OnEpisodeReset();

        float ComputeReward(string agentId, ScholaAgent agent);
    }
}
