// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace AMD.Schola
{
    internal readonly struct AgentSlotBinding
    {
        public readonly string Id;
        public readonly ScholaAgent Agent;
        public readonly string AgentType;

        public AgentSlotBinding(string id, ScholaAgent agent, string agentType)
        {
            Id = id;
            Agent = agent;
            AgentType = agentType;
        }
    }

    /// <summary>
    /// Shared Initialize / Reset / Step body for single- and multi-agent environment views:
    /// bind validation, sensor and actuator init, pose snapshot/restore, and hook lookup.
    /// </summary>
    sealed class EnvironmentAgentBinder
    {
        struct TransformSnapshot
        {
            public Transform Transform;
            public Vector3 LocalPosition;
            public Quaternion LocalRotation;
            public Vector3 LocalScale;
        }

        struct BodySnapshot
        {
            public Rigidbody Body;
            public Vector3 Position,
                Velocity,
                AngularVelocity;
            public Quaternion Rotation;
            public bool Kinematic,
                Sleeping;

            public static BodySnapshot Capture(Rigidbody body) =>
                new BodySnapshot
                {
                    Body = body,
                    Position = body.position,
                    Rotation = body.rotation,
                    Velocity = body.linearVelocity,
                    AngularVelocity = body.angularVelocity,
                    Kinematic = body.isKinematic,
                    Sleeping = body.IsSleeping(),
                };

            public void Restore(bool pose)
            {
                if (Body == null)
                    return;
                // Toggling kinematic clears any native force accumulation from an aborted step.
                Body.isKinematic = true;
                if (pose)
                {
                    Body.position = Position;
                    Body.rotation = Rotation;
                }
                Body.isKinematic = Kinematic;
                if (!Kinematic)
                {
                    Body.linearVelocity = Velocity;
                    Body.angularVelocity = AngularVelocity;
                }
                if (Sleeping)
                    Body.Sleep();
                else
                    Body.WakeUp();
            }
        }

        readonly Dictionary<Rigidbody, BodySnapshot> m_Bodies =
            new Dictionary<Rigidbody, BodySnapshot>();
        readonly Dictionary<Rigidbody, BodySnapshot> m_Frozen =
            new Dictionary<Rigidbody, BodySnapshot>();
        readonly Dictionary<string, HashSet<Rigidbody>> m_AgentBodies =
            new Dictionary<string, HashSet<Rigidbody>>();
        readonly HashSet<string> m_Active = new HashSet<string>();
        public bool RequiresPhysicsStepping =>
            m_Bound.Values.Any(agent =>
                agent
                    .EffectiveActuators()
                    .OfType<IPhysicsActuator>()
                    .Any(actuator => actuator.Body != null)
            );
        public PhysicsScene PhysicsScene => m_Host.gameObject.scene.GetPhysicsScene();
        public IReadOnlyCollection<Rigidbody> PhysicsBodies => m_Bodies.Keys;

        readonly ScholaEnvironmentComponent m_Host;
        readonly Dictionary<string, ScholaAgent> m_Bound = new Dictionary<string, ScholaAgent>(
            StringComparer.Ordinal
        );
        readonly Dictionary<ScholaAgent, int> m_AgentConfigVersions =
            new Dictionary<ScholaAgent, int>();
        readonly List<TransformSnapshot> m_PoseSnapshot = new List<TransformSnapshot>();
        readonly Dictionary<Transform, TransformSnapshot> m_StartupPoseSnapshot =
            new Dictionary<Transform, TransformSnapshot>();
        Dictionary<string, InteractionDefinition> m_Definitions;
        bool m_Initialized;
        bool m_WarnedUnhandledSeed;
        bool m_WarnedUnhandledOptions;

        public EnvironmentAgentBinder(ScholaEnvironmentComponent host)
        {
            m_Host = host ?? throw new ArgumentNullException(nameof(host));
        }

        public bool IsInitialized => m_Initialized && !HasStaleAgentConfiguration();

        public void Invalidate()
        {
            m_Initialized = false;
            m_StartupPoseSnapshot.Clear();
        }

        /// <summary>
        /// Captures initial poses at Play Mode startup before any frame updates or physics run,
        /// so delayed trainer connections still reset back to the scene's starting pose.
        /// Never throws on incomplete Inspector configuration.
        /// </summary>
        public void CaptureStartupPoses(
            IReadOnlyList<AgentSlotBinding> slots,
            bool autoCollectWhenEmpty
        )
        {
            m_StartupPoseSnapshot.Clear();
            var resolved = slots;
            if ((resolved == null || resolved.Count == 0) && autoCollectWhenEmpty)
            {
                resolved = CollectAgentsUnderHost();
            }

            if (resolved == null || resolved.Count == 0)
            {
                return;
            }

            foreach (var slot in resolved)
            {
                if (slot.Agent == null)
                {
                    continue;
                }

                CaptureStartupHierarchy(slot.Agent.transform);

                IReadOnlyList<IActuator> actuators;
                try
                {
                    actuators = slot.Agent.EffectiveActuators();
                }
                catch (InvalidOperationException)
                {
                    continue;
                }

                foreach (var actuator in actuators)
                {
                    if (actuator is Component component && component != null)
                    {
                        CaptureStartupHierarchy(component.transform);
                        if (actuator is RotationActuator rotation && rotation.AimTarget != null)
                            CaptureStartupHierarchy(rotation.AimTarget);
                    }
                }
            }
        }

        /// <summary>
        /// Binds agents, inits sensors and actuators, snapshots poses, and returns one
        /// definition per agent id. Later calls return the first definitions until
        /// <see cref="Invalidate"/> runs or a bound agent's sensor/actuator lists change.
        /// </summary>
        /// <param name="slots">Author-assigned agent slots. May be empty when auto-collect is on.</param>
        /// <param name="autoCollectWhenEmpty">
        /// When true and <paramref name="slots"/> is empty, collect every
        /// <see cref="ScholaAgent"/> under the host (stopping at nested environments).
        /// </param>
        /// <param name="resolveBlankId">Maps a blank-id agent to its wire key.</param>
        /// <param name="ownerTypeName">Type name used in exception and warning text.</param>
        public IReadOnlyDictionary<string, InteractionDefinition> Initialize(
            IReadOnlyList<AgentSlotBinding> slots,
            bool autoCollectWhenEmpty,
            Func<ScholaAgent, string> resolveBlankId,
            string ownerTypeName
        )
        {
            if (m_Initialized && !HasStaleAgentConfiguration())
            {
                return m_Definitions;
            }

            if (resolveBlankId == null)
            {
                throw new ArgumentNullException(nameof(resolveBlankId));
            }

            try
            {
                var agentTypes = BindAgents(
                    slots,
                    autoCollectWhenEmpty,
                    resolveBlankId,
                    ownerTypeName
                );

                foreach (var agent in m_Bound.Values)
                {
                    agent.Init();
                }

                var definitions = new Dictionary<string, InteractionDefinition>();
                foreach (var pair in m_Bound)
                {
                    var observationSpace = pair.Value.Define();
                    if (observationSpace is DictSpace obsDict && obsDict.Spaces.Count == 0)
                    {
                        throw new InvalidOperationException(
                            $"{ownerTypeName} agent '{pair.Key}' on '{pair.Value.name}' has no sensors. "
                                + $"Assign at least one {nameof(ISensor)}."
                        );
                    }

                    var actionSpace = pair.Value.DefineActionSpace();
                    if (actionSpace is DictSpace actDict && actDict.Spaces.Count == 0)
                    {
                        throw new InvalidOperationException(
                            $"{ownerTypeName} agent '{pair.Key}' on '{pair.Value.name}' has no actuators. "
                                + $"Assign at least one {nameof(IActuator)}."
                        );
                    }

                    definitions[pair.Key] = new InteractionDefinition(
                        observationSpace,
                        actionSpace,
                        agentTypes[pair.Key]
                    );
                }

                SnapshotPoses();
                SnapshotBodies();
                m_AgentConfigVersions.Clear();
                foreach (var agent in m_Bound.Values)
                {
                    m_AgentConfigVersions[agent] = agent.ConfigurationVersion;
                }

                WarnAboutMissingHooks(ownerTypeName);
                m_Definitions = definitions;
                m_Initialized = true;
                return definitions;
            }
            catch
            {
                ReleasePhysics();
                m_Bodies.Clear();
                m_AgentBodies.Clear();
                m_Bound.Clear();
                m_AgentConfigVersions.Clear();
                m_PoseSnapshot.Clear();
                m_Definitions = null;
                m_Initialized = false;
                throw;
            }
        }

        public void Seed(int seed)
        {
            var handled = m_Host.HasSeedOverride;
            m_Host.NotifySeed(seed);

            var listeners = CollectEnvironmentListeners<ISeedable>();
            foreach (var listener in listeners)
            {
                listener.OnSeed(seed);
                handled = true;
            }

            if (!handled && !m_WarnedUnhandledSeed)
            {
                m_WarnedUnhandledSeed = true;
                Debug.LogWarning(
                    $"{m_Host.GetType().Name} on '{m_Host.name}' received Seed({seed}), "
                        + $"but no {nameof(ISeedable)} component or OnSeed override handled it.",
                    m_Host
                );
            }
        }

        public void SetOptions(IReadOnlyDictionary<string, string> options)
        {
            var handled = m_Host.HasOptionsOverride;
            m_Host.NotifySetOptions(options);

            var listeners = CollectEnvironmentListeners<IEnvironmentOptions>();
            foreach (var listener in listeners)
            {
                listener.OnSetOptions(options);
                handled = true;
            }

            if (!handled && options != null && options.Count > 0 && !m_WarnedUnhandledOptions)
            {
                m_WarnedUnhandledOptions = true;
                Debug.LogWarning(
                    $"{m_Host.GetType().Name} on '{m_Host.name}' received reset options, "
                        + $"but no {nameof(IEnvironmentOptions)} component or OnSetOptions override handled them.",
                    m_Host
                );
            }
        }

        public IReadOnlyDictionary<string, InitialAgentState> Reset(string ownerTypeName)
        {
            EnsureInitializedForOperation("resetting", ownerTypeName);

            foreach (var pair in m_Bound)
            {
                if (pair.Value == null)
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} agent '{pair.Key}' was destroyed."
                    );
                }
            }

            m_Host.NotifyBeforeReset();
            ReleasePhysics();
            foreach (var body in m_Bodies.Values)
                body.Restore(true);
            RestorePoses();
            m_Active.UnionWith(m_Bound.Keys);

            // Deduplicate so one component implementing multiple resettable interfaces is
            // reset only once per episode.
            var resetHooks = new HashSet<object>();

            foreach (var hostReward in CollectHostHooks<IAgentReward>())
            {
                if (resetHooks.Add(hostReward))
                {
                    hostReward.OnEpisodeReset();
                }
            }

            foreach (var hostStatus in CollectHostHooks<IAgentEpisodeStatus>())
            {
                if (resetHooks.Add(hostStatus))
                {
                    hostStatus.OnEpisodeReset();
                }
            }

            foreach (var hostResettable in CollectHostHooks<IEpisodeResettable>())
            {
                if (resetHooks.Add(hostResettable))
                {
                    hostResettable.OnEpisodeReset();
                }
            }

            foreach (var agent in m_Bound.Values)
            {
                foreach (var sensor in agent.Sensors)
                {
                    if (
                        sensor is IEpisodeResettable resettable
                        && IsEnabledHook(resettable)
                        && resetHooks.Add(resettable)
                    )
                    {
                        resettable.OnEpisodeReset();
                    }
                }

                foreach (var actuator in agent.EffectiveActuators())
                {
                    if (
                        actuator is IEpisodeResettable resettable
                        && IsEnabledHook(resettable)
                        && resetHooks.Add(resettable)
                    )
                    {
                        resettable.OnEpisodeReset();
                    }
                }

                foreach (var reward in FindHooks<IReward>(agent))
                {
                    if (resetHooks.Add(reward))
                    {
                        reward.OnEpisodeReset();
                    }
                }

                foreach (var status in FindHooks<IEpisodeStatus>(agent))
                {
                    if (resetHooks.Add(status))
                    {
                        status.OnEpisodeReset();
                    }
                }

                foreach (var resettable in FindHooks<IEpisodeResettable>(agent))
                {
                    if (resetHooks.Add(resettable))
                    {
                        resettable.OnEpisodeReset();
                    }
                }
            }

            Physics.SyncTransforms();
            var hostInfoProviders = CollectHostHooks<IAgentInfoProvider>();
            var initial = new Dictionary<string, InitialAgentState>(m_Bound.Count);
            foreach (var pair in m_Bound)
            {
                var state = new InitialAgentState { Observations = pair.Value.Observe() };
                PopulateInfo(pair.Key, pair.Value, hostInfoProviders, state.Info);
                initial[pair.Key] = state;
            }

            m_Host.NotifyAfterReset(initial);
            return initial;
        }

        public IReadOnlyDictionary<string, AgentState> Step(
            IReadOnlyDictionary<string, Point> actions,
            string ownerTypeName
        )
        {
            ValidateActions(actions, ownerTypeName);
            if (RequiresPhysicsStepping)
                throw new InvalidOperationException(
                    "Step cannot advance Rigidbody actuators. Use a dedicated-physics TrainingBatchSession "
                        + "or GrpcTrainingServer with Dedicated Physics enabled."
                );
            m_Host.NotifyBeforeStep(actions);
            foreach (var pair in actions)
                m_Bound[pair.Key].ActValidated(pair.Value);
            return CollectStates(actions);
        }

        public void ValidateActions(
            IReadOnlyDictionary<string, Point> actions,
            string ownerTypeName
        )
        {
            if (actions == null)
            {
                throw new ArgumentNullException(nameof(actions));
            }

            EnsureInitializedForOperation("stepping", ownerTypeName);

            foreach (var pair in actions)
            {
                if (!m_Bound.TryGetValue(pair.Key, out var agent))
                {
                    throw new ArgumentException($"Unknown agent id '{pair.Key}'.", nameof(actions));
                }

                if (agent == null)
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} agent '{pair.Key}' was destroyed."
                    );
                }

                if (pair.Value == null)
                {
                    throw new ArgumentException(
                        $"Missing action for agent '{pair.Key}'.",
                        nameof(actions)
                    );
                }

                agent.ValidateAction(pair.Value);
            }
        }

        public void ApplyActions(IReadOnlyDictionary<string, Point> actions, string ownerTypeName)
        {
            // The whole batch was validated before any environment is mutated.
            SetActiveAgents(actions.Keys);
            m_Host.NotifyBeforeStep(actions);
            foreach (var pair in actions)
                m_Bound[pair.Key].ActValidated(pair.Value);
        }

        public void ApplyPhysics(float deltaTime)
        {
            foreach (var id in m_Active)
            foreach (var actuator in m_Bound[id].EffectiveActuators().OfType<IPhysicsActuator>())
                actuator.ApplyPhysics(deltaTime);
        }

        public IReadOnlyDictionary<string, AgentState> CollectStates(
            IReadOnlyDictionary<string, Point> actions
        )
        {
            InvokeStepHooks(actions.Keys);

            var hostRewards = CollectHostHooks<IAgentReward>();
            var hostStatuses = CollectHostHooks<IAgentEpisodeStatus>();
            var hostInfoProviders = CollectHostHooks<IAgentInfoProvider>();

            var states = new Dictionary<string, AgentState>(actions.Count);
            foreach (var id in actions.Keys)
            {
                var agent = m_Bound[id];
                var reward = 0f;
                foreach (var rewardHook in FindHooks<IReward>(agent))
                {
                    reward += rewardHook.ComputeReward();
                }

                foreach (var hostReward in hostRewards)
                {
                    reward += hostReward.ComputeReward(id, agent);
                }

                var terminated = false;
                var truncated = false;
                foreach (var statusHook in FindHooks<IEpisodeStatus>(agent))
                {
                    statusHook.GetStatus(out var hookTerminated, out var hookTruncated);
                    terminated |= hookTerminated;
                    truncated |= hookTruncated;
                }

                foreach (var hostStatus in hostStatuses)
                {
                    hostStatus.GetStatus(id, agent, out var hookTerminated, out var hookTruncated);
                    terminated |= hookTerminated;
                    truncated |= hookTruncated;
                }

                states[id] = new AgentState
                {
                    Reward = reward,
                    Terminated = terminated,
                    Truncated = truncated,
                };
            }

            // Collect observations and info only after every stepped agent's hooks have run so
            // all agents observe the same settled post-step scene state.
            foreach (var id in actions.Keys)
            {
                var agent = m_Bound[id];
                states[id].Observations = agent.Observe();
                PopulateInfo(id, agent, hostInfoProviders, states[id].Info);
            }

            m_Host.NotifyAfterStep(states);
            return states;
        }

        public void SetActiveAgents(IEnumerable<string> ids)
        {
            var active = new HashSet<string>(ids);
            if (active.Any(id => !m_Bound.ContainsKey(id)))
                throw new ArgumentException("Unknown active agent.");
            m_Active.Clear();
            m_Active.UnionWith(active);
            foreach (var pair in m_AgentBodies)
            foreach (var body in pair.Value)
            {
                if (body == null)
                    continue;
                if (active.Contains(pair.Key))
                {
                    if (m_Frozen.TryGetValue(body, out var state))
                    {
                        state.Restore(false);
                        m_Frozen.Remove(body);
                    }
                }
                else if (!m_Frozen.ContainsKey(body))
                {
                    m_Frozen.Add(body, BodySnapshot.Capture(body));
                    body.isKinematic = true;
                    foreach (
                        var actuator in m_Bound[pair.Key]
                            .EffectiveActuators()
                            .OfType<IPhysicsActuator>()
                    )
                        actuator.ClearPhysicsAction();
                }
            }
        }

        public void ReleasePhysics()
        {
            foreach (var snapshot in m_Frozen.Values)
                snapshot.Restore(false);
            m_Frozen.Clear();
            m_Active.Clear();
            foreach (var agent in m_Bound.Values)
            foreach (var actuator in agent.EffectiveActuators().OfType<IPhysicsActuator>())
                actuator.ClearPhysicsAction();
        }

        void SnapshotBodies()
        {
            m_Bodies.Clear();
            m_AgentBodies.Clear();
            m_Active.Clear();
            foreach (var pair in m_Bound)
            {
                var bodies = new HashSet<Rigidbody>(
                    pair.Value.GetComponentsInChildren<Rigidbody>(true)
                        .Where(body => body.GetComponentInParent<ScholaAgent>() == pair.Value)
                );
                foreach (var actuator in pair.Value.EffectiveActuators().OfType<IPhysicsActuator>())
                    if (actuator.Body != null)
                        bodies.Add(actuator.Body);
                m_AgentBodies.Add(pair.Key, bodies);
                foreach (var body in bodies)
                {
                    if (m_Bodies.ContainsKey(body))
                        throw new InvalidOperationException(
                            "A Rigidbody cannot be controlled by multiple agents."
                        );
                    m_Bodies.Add(body, BodySnapshot.Capture(body));
                    CapturePose(
                        body.transform,
                        new HashSet<Transform>(m_PoseSnapshot.Select(pose => pose.Transform))
                    );
                }
            }
            m_Active.UnionWith(m_Bound.Keys);
        }

        void EnsureInitializedForOperation(string operation, string ownerTypeName)
        {
            if (!m_Initialized)
            {
                throw new InvalidOperationException(
                    $"Call {nameof(Initialize)} before {operation} {ownerTypeName}."
                );
            }

            if (HasStaleAgentConfiguration())
            {
                throw new InvalidOperationException(
                    $"Agent sensors or actuators changed on {ownerTypeName}; "
                        + $"call {nameof(Initialize)} before {operation}."
                );
            }
        }

        bool HasStaleAgentConfiguration()
        {
            foreach (var pair in m_AgentConfigVersions)
            {
                if (pair.Key != null && pair.Key.ConfigurationVersion != pair.Value)
                {
                    return true;
                }
            }

            return false;
        }

        void InvokeStepHooks(IEnumerable<string> steppedAgentIds)
        {
            var invoked = new HashSet<object>();
            foreach (var hostHook in CollectHostHooks<IEnvironmentStepHook>())
            {
                if (invoked.Add(hostHook))
                {
                    hostHook.OnAfterActions();
                }
            }

            foreach (var id in steppedAgentIds)
            {
                var agent = m_Bound[id];
                foreach (var hook in FindHooks<IEnvironmentStepHook>(agent))
                {
                    if (invoked.Add(hook))
                    {
                        hook.OnAfterActions();
                    }
                }
            }
        }

        void PopulateInfo(
            string agentId,
            ScholaAgent agent,
            List<IAgentInfoProvider> hostProviders,
            IDictionary<string, string> info
        )
        {
            var invoked = new HashSet<object>();
            foreach (var provider in hostProviders)
            {
                if (invoked.Add(provider))
                {
                    provider.CollectInfo(agentId, agent, info);
                }
            }

            foreach (var provider in FindHooks<IAgentInfoProvider>(agent))
            {
                if (invoked.Add(provider))
                {
                    provider.CollectInfo(agentId, agent, info);
                }
            }
        }

        List<T> CollectEnvironmentListeners<T>()
            where T : class
        {
            var seen = new HashSet<object>();
            var results = new List<T>();

            void AddUnique(List<T> candidates)
            {
                foreach (var item in candidates)
                {
                    if (seen.Add(item))
                    {
                        results.Add(item);
                    }
                }
            }

            var hostCandidates = new List<T>();
            CollectEnabledComponents(m_Host.gameObject, hostCandidates);
            CollectHooksInChildren(m_Host.transform, hostCandidates);
            AddUnique(hostCandidates);

            foreach (var agent in m_Bound.Values)
            {
                if (agent == null)
                {
                    continue;
                }

                var agentCandidates = new List<T>();
                CollectEnabledComponents(agent.gameObject, agentCandidates);
                CollectHooksInChildren(agent.transform, agentCandidates);
                AddUnique(agentCandidates);
            }

            return results;
        }

        List<T> CollectHostHooks<T>()
            where T : class
        {
            var results = new List<T>();
            CollectEnabledComponents(m_Host.gameObject, results);
            CollectHooksInChildren(m_Host.transform, results);
            return results;
        }

        internal List<AgentSlotBinding> CollectAgentsUnderHost()
        {
            var collected = new List<AgentSlotBinding>();
            if (!m_Host.gameObject.activeInHierarchy)
            {
                return collected;
            }

            foreach (var found in m_Host.GetComponents<ScholaAgent>())
            {
                collected.Add(new AgentSlotBinding(null, found, ""));
            }

            CollectAgentsInChildren(m_Host.transform, collected);
            return collected;
        }

        static void CollectAgentsInChildren(Transform parent, List<AgentSlotBinding> results)
        {
            for (var i = 0; i < parent.childCount; i++)
            {
                var child = parent.GetChild(i);
                if (
                    !child.gameObject.activeInHierarchy
                    || child.GetComponent<ScholaEnvironmentComponent>() != null
                )
                {
                    continue;
                }

                foreach (var found in child.GetComponents<ScholaAgent>())
                {
                    results.Add(new AgentSlotBinding(null, found, ""));
                }

                CollectAgentsInChildren(child, results);
            }
        }

        Dictionary<string, string> BindAgents(
            IReadOnlyList<AgentSlotBinding> slots,
            bool autoCollectWhenEmpty,
            Func<ScholaAgent, string> resolveBlankId,
            string ownerTypeName
        )
        {
            m_Initialized = false;
            m_Bound.Clear();

            var resolved = slots;
            if ((resolved == null || resolved.Count == 0) && autoCollectWhenEmpty)
            {
                resolved = CollectAgentsUnderHost();
            }

            if (resolved == null || resolved.Count == 0)
            {
                throw new InvalidOperationException(
                    $"{ownerTypeName} on '{m_Host.name}' has no {nameof(ScholaAgent)}. "
                        + "Assign one or add one under this GameObject."
                );
            }

            var agentTypes = new Dictionary<string, string>(StringComparer.Ordinal);
            var seenAgents = new HashSet<ScholaAgent>();
            foreach (var slot in resolved)
            {
                if (slot.Agent == null)
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} on '{m_Host.name}' has an empty agent slot."
                    );
                }

                if (!seenAgents.Add(slot.Agent))
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} agent '{slot.Agent.name}' is registered more than once."
                    );
                }

                var id = string.IsNullOrWhiteSpace(slot.Id) ? resolveBlankId(slot.Agent) : slot.Id;
                if (string.IsNullOrWhiteSpace(id))
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} on '{m_Host.name}' has an agent with an empty id. "
                            + "Assign a non-empty id or name the agent GameObject."
                    );
                }

                if (m_Bound.ContainsKey(id))
                {
                    throw new InvalidOperationException(
                        $"{ownerTypeName} on '{m_Host.name}' has two agents with id '{id}'. "
                            + "Give each agent a unique id."
                    );
                }

                m_Bound.Add(id, slot.Agent);
                agentTypes.Add(id, slot.AgentType?.Trim() ?? "");
            }

            if (
                m_Bound.Count > 1
                && m_Host.GetComponent<ScholaAgent>() == null
                && (
                    GetEnabledComponent<IReward>(m_Host.gameObject) != null
                    || GetEnabledComponent<IEpisodeStatus>(m_Host.gameObject) != null
                )
            )
            {
                Debug.LogWarning(
                    $"{ownerTypeName} on '{m_Host.name}' has several agents, so reward and "
                        + "episode status components on its own GameObject are ignored. "
                        + "Put them on each agent instead.",
                    m_Host
                );
            }

            return agentTypes;
        }

        void WarnAboutMissingHooks(string ownerTypeName)
        {
            var hasHostReward = CollectHostHooks<IAgentReward>().Count > 0;
            var hasHostStatus = CollectHostHooks<IAgentEpisodeStatus>().Count > 0;

            foreach (var pair in m_Bound)
            {
                if (!hasHostReward && FindHooks<IReward>(pair.Value).Count == 0)
                {
                    Debug.LogWarning(
                        $"{ownerTypeName} agent '{pair.Key}' has no {nameof(IReward)}, "
                            + "so its reward is always 0.",
                        pair.Value
                    );
                }

                if (!hasHostStatus && FindHooks<IEpisodeStatus>(pair.Value).Count == 0)
                {
                    Debug.LogWarning(
                        $"{ownerTypeName} agent '{pair.Key}' has no "
                            + $"{nameof(IEpisodeStatus)}, so its episodes never end on their own.",
                        pair.Value
                    );
                }
            }
        }

        List<T> FindHooks<T>(ScholaAgent agent)
            where T : class
        {
            var results = new List<T>();
            CollectEnabledComponents(agent.gameObject, results);
            CollectHooksInChildren(agent.transform, results);
            if (results.Count > 0 || m_Bound.Count != 1)
            {
                return results;
            }

            CollectEnabledComponents(m_Host.gameObject, results);
            CollectHooksInChildren(m_Host.transform, results);
            return results;
        }

        static bool IsEnabledHook<T>(T hook)
            where T : class
        {
            if (hook is UnityEngine.Object unityObject && unityObject == null)
            {
                return false;
            }

            return !(hook is Behaviour behaviour) || behaviour.enabled;
        }

        static T GetEnabledComponent<T>(GameObject gameObject)
            where T : class
        {
            foreach (var candidate in gameObject.GetComponents<T>())
            {
                if (IsEnabledHook(candidate))
                {
                    return candidate;
                }
            }

            return null;
        }

        static void CollectEnabledComponents<T>(GameObject gameObject, List<T> results)
            where T : class
        {
            foreach (var candidate in gameObject.GetComponents<T>())
            {
                if (IsEnabledHook(candidate))
                {
                    results.Add(candidate);
                }
            }
        }

        /// <summary>
        /// Depth-first search of active descendants for enabled hooks. A nested
        /// <see cref="ScholaAgent"/> or <see cref="ScholaEnvironmentComponent"/> owns its own
        /// hooks, so its subtree is not searched for another agent.
        /// </summary>
        static void CollectHooksInChildren<T>(Transform parent, List<T> results)
            where T : class
        {
            for (var i = 0; i < parent.childCount; i++)
            {
                var child = parent.GetChild(i);
                if (
                    !child.gameObject.activeInHierarchy
                    || child.GetComponent<ScholaAgent>() != null
                    || child.GetComponent<ScholaEnvironmentComponent>() != null
                )
                {
                    continue;
                }

                CollectEnabledComponents(child.gameObject, results);
                CollectHooksInChildren(child, results);
            }
        }

        void CaptureStartupHierarchy(Transform root)
        {
            if (root == null)
            {
                return;
            }

            foreach (var target in root.GetComponentsInChildren<Transform>(true))
            {
                if (target == null || m_StartupPoseSnapshot.ContainsKey(target))
                {
                    continue;
                }

                m_StartupPoseSnapshot[target] = new TransformSnapshot
                {
                    Transform = target,
                    LocalPosition = target.localPosition,
                    LocalRotation = target.localRotation,
                    LocalScale = target.localScale,
                };
            }
        }

        void SnapshotPoses()
        {
            m_PoseSnapshot.Clear();
            var seen = new HashSet<Transform>();
            foreach (var agent in m_Bound.Values)
            {
                foreach (var transform in agent.GetComponentsInChildren<Transform>(true))
                {
                    CapturePose(transform, seen);
                }

                // Actuators may be bound to parent or sibling objects, not only descendants.
                foreach (var actuator in agent.EffectiveActuators())
                {
                    if (actuator is Component component)
                    {
                        foreach (
                            var transform in component.GetComponentsInChildren<Transform>(true)
                        )
                        {
                            CapturePose(transform, seen);
                        }
                        if (actuator is RotationActuator rotation && rotation.AimTarget != null)
                            CapturePose(rotation.AimTarget, seen);
                    }
                }
            }
        }

        void CapturePose(Transform target, HashSet<Transform> seen)
        {
            if (target == null || !seen.Add(target))
            {
                return;
            }

            if (m_StartupPoseSnapshot.TryGetValue(target, out var startupPose))
            {
                m_PoseSnapshot.Add(startupPose);
                return;
            }

            m_PoseSnapshot.Add(
                new TransformSnapshot
                {
                    Transform = target,
                    LocalPosition = target.localPosition,
                    LocalRotation = target.localRotation,
                    LocalScale = target.localScale,
                }
            );
        }

        void RestorePoses()
        {
            foreach (var pose in m_PoseSnapshot)
            {
                if (pose.Transform == null)
                {
                    continue;
                }

                pose.Transform.localPosition = pose.LocalPosition;
                pose.Transform.localRotation = pose.LocalRotation;
                pose.Transform.localScale = pose.LocalScale;
            }
        }
    }
}
