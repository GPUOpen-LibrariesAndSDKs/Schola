// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Environment-level per-agent episode-status hook. Unlike <see cref="IEpisodeStatus"/>,
    /// receives the agent id and component so a single component on the environment root can
    /// evaluate team or per-agent termination and truncation in a
    /// <see cref="MultiAgentEnvironment"/>.
    /// </summary>
    public interface IAgentEpisodeStatus
    {
        /// <summary>
        /// Clears per-episode status state. Called once per <see cref="IScholaEnvironment.Reset"/>
        /// after restoring snapshot poses and before collecting initial observations.
        /// </summary>
        void OnEpisodeReset();

        void GetStatus(string agentId, ScholaAgent agent, out bool terminated, out bool truncated);
    }
}
