// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>
    /// Training environment contract for one or more agents, mirroring Unreal
    /// <c>IScholaEnvironment</c> with C# return values instead of out-params.
    /// Agent identity is the dictionary key. <see cref="AgentState"/> has no agent-id field.
    /// A one-agent environment is a one-entry map.
    /// </summary>
    /// <remarks>
    /// The set of agent ids is fixed by <see cref="Initialize"/>. The environment only moves
    /// the agents it is given actions for. Which agents must act, and what a finished agent
    /// reports while it waits for the rest of the episode, is decided by the caller
    /// (<c>TrainingSession</c> for training).
    /// </remarks>
    public interface IScholaEnvironment
    {
        /// <summary>Prepares the environment and returns one definition per agent id.</summary>
        IReadOnlyDictionary<string, InteractionDefinition> Initialize();

        void Seed(int seed);

        void SetOptions(IReadOnlyDictionary<string, string> options);

        /// <summary>Starts a new episode and returns one initial state per agent id.</summary>
        IReadOnlyDictionary<string, InitialAgentState> Reset();

        /// <summary>Advances the agents in <paramref name="actions"/> by one step.</summary>
        /// <param name="actions">
        /// One action per agent to step. Agents left out are not moved and their hooks are not
        /// called. An id that <see cref="Initialize"/> did not return, or a null or malformed
        /// action, is an error and must leave the scene unchanged.
        /// </param>
        /// <returns>One fresh state for every agent in <paramref name="actions"/>.</returns>
        IReadOnlyDictionary<string, AgentState> Step(IReadOnlyDictionary<string, Point> actions);
    }
}
