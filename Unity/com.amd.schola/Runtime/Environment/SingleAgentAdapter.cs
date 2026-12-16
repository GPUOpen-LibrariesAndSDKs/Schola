// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>
    /// Training glue that wraps a <see cref="SingleAgentEnvironment"/> as a one-entry
    /// <see cref="IScholaEnvironment"/> keyed by <see cref="DefaultAgentId"/>. Matches Unreal's
    /// single-agent adapter, which always injects <c>"SingleAgent"</c>.
    /// </summary>
    /// <remarks>
    /// Authors use <see cref="SingleAgentEnvironment"/>; servers and sessions keep this adapter
    /// as the <see cref="IScholaEnvironment"/> they call. Prefer resolving once via
    /// <see cref="SingleAgentEnvironment.AsTrainingEnvironment"/>.
    /// </remarks>
    public sealed class SingleAgentAdapter : IPhasedScholaEnvironment
    {
        /// <summary>Wire key for the lone agent. Matches Unreal.</summary>
        public const string DefaultAgentId = "SingleAgent";

        readonly SingleAgentEnvironment m_Environment;
        readonly EnvironmentAgentBinder m_Binder;
        int m_ConfigVersion;

        public SingleAgentAdapter(SingleAgentEnvironment environment)
        {
            m_Environment = environment ?? throw new ArgumentNullException(nameof(environment));
            m_Binder = new EnvironmentAgentBinder(environment);
            m_ConfigVersion = environment.ConfigVersion;
        }

        internal bool IsInitialized =>
            m_ConfigVersion == m_Environment.ConfigVersion && m_Binder.IsInitialized;

        internal void Invalidate() => m_Binder.Invalidate();

        internal void CaptureStartupPoses()
        {
            var agent = m_Environment.Agent;
            if (agent == null)
            {
                var discovered = m_Binder.CollectAgentsUnderHost();
                if (discovered.Count != 1)
                {
                    return;
                }

                agent = discovered[0].Agent;
            }

            m_Binder.CaptureStartupPoses(
                new[] { new AgentSlotBinding(DefaultAgentId, agent, "") },
                autoCollectWhenEmpty: false
            );
        }

        void SyncConfigVersion()
        {
            if (m_ConfigVersion != m_Environment.ConfigVersion)
            {
                m_ConfigVersion = m_Environment.ConfigVersion;
                m_Binder.Invalidate();
            }
        }

        /// <inheritdoc />
        public IReadOnlyDictionary<string, InteractionDefinition> Initialize()
        {
            SyncConfigVersion();

            var agent = m_Environment.Agent;
            if (agent == null)
            {
                var discovered = m_Binder.CollectAgentsUnderHost();
                if (discovered.Count == 0)
                {
                    throw new InvalidOperationException(
                        $"{nameof(SingleAgentEnvironment)} on '{m_Environment.name}' has no "
                            + $"{nameof(ScholaAgent)}. Assign one with {nameof(SingleAgentEnvironment.SetAgent)} "
                            + "or the Agent field, or place one under this GameObject."
                    );
                }

                if (discovered.Count > 1)
                {
                    throw new InvalidOperationException(
                        $"{nameof(SingleAgentEnvironment)} on '{m_Environment.name}' found "
                            + $"{discovered.Count} {nameof(ScholaAgent)} components under it. "
                            + $"Assign one in the Agent field or use {nameof(MultiAgentEnvironment)}."
                    );
                }

                agent = discovered[0].Agent;
            }

            return m_Binder.Initialize(
                new[] { new AgentSlotBinding(DefaultAgentId, agent, "") },
                autoCollectWhenEmpty: false,
                resolveBlankId: _ => DefaultAgentId,
                ownerTypeName: nameof(SingleAgentEnvironment)
            );
        }

        /// <inheritdoc />
        public void Seed(int seed) => m_Binder.Seed(seed);

        /// <inheritdoc />
        public void SetOptions(IReadOnlyDictionary<string, string> options) =>
            m_Binder.SetOptions(options);

        /// <inheritdoc />
        public IReadOnlyDictionary<string, InitialAgentState> Reset()
        {
            SyncConfigVersion();
            return m_Binder.Reset(nameof(SingleAgentEnvironment));
        }

        /// <inheritdoc />
        public IReadOnlyDictionary<string, AgentState> Step(
            IReadOnlyDictionary<string, Point> actions
        )
        {
            SyncConfigVersion();
            return m_Binder.Step(actions, nameof(SingleAgentEnvironment));
        }

        public bool RequiresPhysicsStepping => m_Binder.RequiresPhysicsStepping;
        public UnityEngine.PhysicsScene PhysicsScene => m_Binder.PhysicsScene;
        public IReadOnlyCollection<UnityEngine.Rigidbody> PhysicsBodies => m_Binder.PhysicsBodies;

        public void ValidateActions(IReadOnlyDictionary<string, Point> actions) =>
            ValidateCurrentActions(actions);

        void ValidateCurrentActions(IReadOnlyDictionary<string, Point> actions)
        {
            SyncConfigVersion();
            m_Binder.ValidateActions(actions, nameof(SingleAgentEnvironment));
        }

        public void ApplyActions(IReadOnlyDictionary<string, Point> actions) =>
            m_Binder.ApplyActions(actions, nameof(SingleAgentEnvironment));

        public void ApplyPhysics(float deltaTime) => m_Binder.ApplyPhysics(deltaTime);

        public IReadOnlyDictionary<string, AgentState> CollectStates(
            IReadOnlyDictionary<string, Point> actions
        ) => m_Binder.CollectStates(actions);

        public void SetActiveAgents(IEnumerable<string> ids) => m_Binder.SetActiveAgents(ids);

        public void ReleasePhysics() => m_Binder.ReleasePhysics();
    }
}
