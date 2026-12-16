// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// User-facing multi-agent training environment. Agents are keyed by string id.
    /// Blank ids always resolve to the agent's GameObject name — never
    /// <see cref="SingleAgentAdapter.DefaultAgentId"/>.
    /// </summary>
    /// <remarks>
    /// With no agents assigned, every active <see cref="ScholaAgent"/> under this GameObject
    /// is collected. Each agent's <see cref="IReward"/> and <see cref="IEpisodeStatus"/> are
    /// looked up on the agent, then on its children (skipping nested agents). With exactly one
    /// bound agent, hooks anywhere under this GameObject are used as a last resort.
    /// </remarks>
    [DisallowMultipleComponent]
    [AddComponentMenu("Schola/Multi Agent Environment")]
    public class MultiAgentEnvironment : ScholaEnvironmentComponent, IPhasedScholaEnvironment
    {
        [Serializable]
        sealed class AgentSlot
        {
            [Tooltip("Leave blank to use the agent's GameObject name.")]
            public string Id;
            public ScholaAgent Agent;

            [Tooltip(
                "Optional RLlib policy group for agents with matching spaces. Leave blank to use the agent ID as the policy ID."
            )]
            public string AgentType = "";
        }

        [SerializeField, Tooltip("Leave empty to use every ScholaAgent under this GameObject.")]
        List<AgentSlot> m_Agents = new List<AgentSlot>();

        EnvironmentAgentBinder m_Binder;

        EnvironmentAgentBinder Binder => m_Binder ??= new EnvironmentAgentBinder(this);

        /// <summary>Snapshot of the configured agent slots in registration order.</summary>
        public IReadOnlyList<KeyValuePair<string, ScholaAgent>> Agents
        {
            get
            {
                var slots = SnapshotSlots();
                var agents = new List<KeyValuePair<string, ScholaAgent>>(slots.Count);
                foreach (var slot in slots)
                {
                    agents.Add(new KeyValuePair<string, ScholaAgent>(slot.Id, slot.Agent));
                }

                return agents;
            }
        }

        /// <summary>Registers <paramref name="agent"/> under <paramref name="id"/>.</summary>
        public void AddAgent(string id, ScholaAgent agent) => AddAgent(id, agent, "");

        /// <summary>Registers an agent with an optional RLlib policy group.</summary>
        public void AddAgent(string id, ScholaAgent agent, string agentType)
        {
            if (agent == null)
            {
                throw new ArgumentNullException(nameof(agent));
            }

            EnsureAgentList()
                .Add(
                    new AgentSlot
                    {
                        Id = id,
                        Agent = agent,
                        AgentType = agentType ?? "",
                    }
                );
            Binder.Invalidate();
        }

        /// <summary>Replaces or inserts an agent, retaining the policy group of an existing slot.</summary>
        /// <remarks>
        /// Matches an explicit slot id, or a blank/whitespace slot whose agent's
        /// GameObject name equals <paramref name="id"/> (the same resolution
        /// <see cref="Initialize"/> uses for wire keys).
        /// </remarks>
        public void SetAgent(string id, ScholaAgent agent) => SetAgentCore(id, agent, null);

        /// <summary>Replaces or inserts an agent and sets its RLlib policy group.</summary>
        /// <remarks>Pass a blank or null type to clear the group.</remarks>
        public void SetAgent(string id, ScholaAgent agent, string agentType) =>
            SetAgentCore(id, agent, agentType ?? "");

        void SetAgentCore(string id, ScholaAgent agent, string agentType)
        {
            if (agent == null)
            {
                throw new ArgumentNullException(nameof(agent));
            }

            var agents = EnsureAgentList();
            foreach (var slot in agents)
            {
                if (!SlotMatchesId(slot, id))
                {
                    continue;
                }

                slot.Agent = agent;
                slot.AgentType = agentType ?? slot.AgentType;
                Binder.Invalidate();
                return;
            }

            agents.Add(
                new AgentSlot
                {
                    Id = id,
                    Agent = agent,
                    AgentType = agentType ?? "",
                }
            );
            Binder.Invalidate();
        }

        /// <summary>Replaces the agent list. A null or blank id uses the GameObject name.</summary>
        public void SetAgents(IEnumerable<KeyValuePair<string, ScholaAgent>> agents)
        {
            if (agents == null)
            {
                throw new ArgumentNullException(nameof(agents));
            }

            m_Agents = new List<AgentSlot>();
            foreach (var pair in agents)
            {
                m_Agents.Add(new AgentSlot { Id = pair.Key, Agent = pair.Value });
            }

            Binder.Invalidate();
        }

        /// <summary>Removes the agent registered under <paramref name="id"/>.</summary>
        /// <remarks>
        /// Matches an explicit slot id, or a blank/whitespace slot whose agent's
        /// GameObject name equals <paramref name="id"/>.
        /// </remarks>
        public bool RemoveAgent(string id)
        {
            var agents = EnsureAgentList();
            for (var i = 0; i < agents.Count; i++)
            {
                if (!SlotMatchesId(agents[i], id))
                {
                    continue;
                }

                agents.RemoveAt(i);
                Binder.Invalidate();
                return true;
            }

            return false;
        }

        /// <summary>Clears every registered agent.</summary>
        public void ClearAgents()
        {
            EnsureAgentList().Clear();
            Binder.Invalidate();
        }

        /// <inheritdoc />
        public override IScholaEnvironment AsTrainingEnvironment() => this;

        protected virtual void Awake()
        {
            if (Application.isPlaying)
            {
                Binder.CaptureStartupPoses(SnapshotSlots(), autoCollectWhenEmpty: true);
            }
        }

        protected virtual void OnValidate()
        {
            if (!Application.isPlaying)
            {
                m_Binder?.Invalidate();
            }
            else if (m_Binder != null && m_Binder.IsInitialized)
            {
                Debug.LogWarning(
                    $"{nameof(MultiAgentEnvironment)} on '{name}' was validated in Play Mode "
                        + "while initialized; keeping the active binding. Call AddAgent/SetAgent/SetAgents "
                        + "or restart Play Mode to rebind.",
                    this
                );
            }

            WarnIfConflictingEnvironmentView();
        }

        /// <inheritdoc />
        public IReadOnlyDictionary<string, InteractionDefinition> Initialize()
        {
            return Binder.Initialize(
                SnapshotSlots(),
                autoCollectWhenEmpty: true,
                resolveBlankId: agent => agent.name,
                ownerTypeName: nameof(MultiAgentEnvironment)
            );
        }

        /// <inheritdoc />
        public void Seed(int seed) => Binder.Seed(seed);

        /// <inheritdoc />
        public void SetOptions(IReadOnlyDictionary<string, string> options) =>
            Binder.SetOptions(options);

        /// <inheritdoc />
        IReadOnlyDictionary<string, InitialAgentState> IScholaEnvironment.Reset() =>
            Binder.Reset(nameof(MultiAgentEnvironment));

        /// <summary>
        /// Restores snapshot poses, resets hooks, and returns one initial state per agent id.
        /// Named separately from Unity's <c>MonoBehaviour.Reset</c> message so Inspector resets do
        /// not trigger episode resets.
        /// </summary>
        public IReadOnlyDictionary<string, InitialAgentState> ResetEnvironment() =>
            Binder.Reset(nameof(MultiAgentEnvironment));

        /// <inheritdoc />
        public IReadOnlyDictionary<string, AgentState> Step(
            IReadOnlyDictionary<string, Point> actions
        ) => Binder.Step(actions, nameof(MultiAgentEnvironment));

        List<AgentSlot> EnsureAgentList()
        {
            return m_Agents ??= new List<AgentSlot>();
        }

        List<AgentSlotBinding> SnapshotSlots()
        {
            var agents = EnsureAgentList();
            var slots = new List<AgentSlotBinding>(agents.Count);
            foreach (var slot in agents)
            {
                if (slot == null)
                {
                    slots.Add(default);
                    continue;
                }

                slots.Add(new AgentSlotBinding(slot.Id, slot.Agent, slot.AgentType));
            }

            return slots;
        }

        /// <summary>
        /// True when <paramref name="id"/> equals the slot's stored id, or the slot
        /// id is blank and <paramref name="id"/> equals the agent's GameObject name.
        /// </summary>
        static bool SlotMatchesId(AgentSlot slot, string id)
        {
            if (slot == null || string.IsNullOrWhiteSpace(id))
            {
                return false;
            }

            if (string.Equals(slot.Id, id, StringComparison.Ordinal))
            {
                return true;
            }

            return string.IsNullOrWhiteSpace(slot.Id)
                && slot.Agent != null
                && string.Equals(slot.Agent.name, id, StringComparison.Ordinal);
        }

        public bool RequiresPhysicsStepping => Binder.RequiresPhysicsStepping;
        public UnityEngine.PhysicsScene PhysicsScene => Binder.PhysicsScene;
        public IReadOnlyCollection<UnityEngine.Rigidbody> PhysicsBodies => Binder.PhysicsBodies;

        public void ValidateActions(IReadOnlyDictionary<string, Point> actions) =>
            Binder.ValidateActions(actions, nameof(MultiAgentEnvironment));

        public void ApplyActions(IReadOnlyDictionary<string, Point> actions) =>
            Binder.ApplyActions(actions, nameof(MultiAgentEnvironment));

        public void ApplyPhysics(float deltaTime) => Binder.ApplyPhysics(deltaTime);

        public IReadOnlyDictionary<string, AgentState> CollectStates(
            IReadOnlyDictionary<string, Point> actions
        ) => Binder.CollectStates(actions);

        public void SetActiveAgents(IEnumerable<string> ids) => Binder.SetActiveAgents(ids);

        public void ReleasePhysics() => Binder.ReleasePhysics();
    }
}
