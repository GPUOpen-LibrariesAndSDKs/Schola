// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>Optional environment contract for a shared, synchronous physics tick.</summary>
    public interface IPhasedScholaEnvironment : IScholaEnvironment
    {
        PhysicsScene PhysicsScene { get; }
        bool RequiresPhysicsStepping { get; }
        IReadOnlyCollection<Rigidbody> PhysicsBodies { get; }
        void ValidateActions(IReadOnlyDictionary<string, Point> actions);

        /// <summary>Apply the same actions after ValidateActions succeeds for the entire batch.</summary>
        void ApplyActions(IReadOnlyDictionary<string, Point> actions);
        void ApplyPhysics(float deltaTime);
        IReadOnlyDictionary<string, AgentState> CollectStates(
            IReadOnlyDictionary<string, Point> actions
        );
        void SetActiveAgents(IEnumerable<string> ids);
        void ReleasePhysics();
    }
}
