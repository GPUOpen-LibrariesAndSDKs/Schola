// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>
    /// Optional hook for populating <see cref="InitialAgentState.Info"/> and
    /// <see cref="AgentState.Info"/> with per-agent diagnostic or training metrics.
    /// </summary>
    public interface IAgentInfoProvider
    {
        void CollectInfo(string agentId, ScholaAgent agent, IDictionary<string, string> info);
    }
}
