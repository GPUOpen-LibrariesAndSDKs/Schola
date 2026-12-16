// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// User-facing single-agent environment. Assign one <see cref="ScholaAgent"/> (or place a
    /// single active agent under this GameObject); training hosts resolve this view through
    /// <see cref="AsTrainingEnvironment"/>, which always wires the agent as
    /// <see cref="SingleAgentAdapter.DefaultAgentId"/>.
    /// </summary>
    [DisallowMultipleComponent]
    [AddComponentMenu("Schola/Single Agent Environment")]
    public class SingleAgentEnvironment : ScholaEnvironmentComponent
    {
        [
            SerializeField,
            Tooltip(
                "The one agent this environment trains. Leave empty to use a single child ScholaAgent."
            )
        ]
        ScholaAgent m_Agent;

        readonly Dictionary<string, Point> m_SingleAction = new Dictionary<string, Point>(
            1,
            StringComparer.Ordinal
        );
        SingleAgentAdapter m_Adapter;

        internal int ConfigVersion { get; private set; }

        /// <summary>The assigned agent, or null when none is set.</summary>
        public ScholaAgent Agent => m_Agent;

        /// <summary>Uses <paramref name="agent"/> as the only agent.</summary>
        public void SetAgent(ScholaAgent agent)
        {
            m_Agent = agent;
            ConfigVersion++;
            m_Adapter?.Invalidate();
        }

        /// <summary>
        /// Initializes the lone agent's sensors and actuators, snapshots poses, and returns its
        /// observation and action spaces.
        /// </summary>
        public InteractionDefinition Initialize() =>
            AsTrainingEnvironment().Initialize()[SingleAgentAdapter.DefaultAgentId];

        /// <summary>Seeds the environment for subsequent resets.</summary>
        public void Seed(int seed) => AsTrainingEnvironment().Seed(seed);

        /// <summary>Supplies environment reset options.</summary>
        public void SetOptions(IReadOnlyDictionary<string, string> options) =>
            AsTrainingEnvironment().SetOptions(options);

        /// <summary>
        /// Restores snapshot poses, resets hooks, and returns the initial state for the lone agent.
        /// Named separately from Unity's <c>MonoBehaviour.Reset</c> message.
        /// </summary>
        public InitialAgentState ResetEnvironment() =>
            AsTrainingEnvironment().Reset()[SingleAgentAdapter.DefaultAgentId];

        /// <summary>Applies <paramref name="action"/> to the lone agent and returns its next state.</summary>
        public AgentState Step(Point action)
        {
            m_SingleAction[SingleAgentAdapter.DefaultAgentId] = action;
            try
            {
                return AsTrainingEnvironment().Step(m_SingleAction)[
                    SingleAgentAdapter.DefaultAgentId
                ];
            }
            finally
            {
                m_SingleAction.Clear();
            }
        }

        /// <inheritdoc />
        public override IScholaEnvironment AsTrainingEnvironment()
        {
            return m_Adapter ??= new SingleAgentAdapter(this);
        }

        protected virtual void Awake()
        {
            if (Application.isPlaying)
            {
                m_Adapter ??= new SingleAgentAdapter(this);
                m_Adapter.CaptureStartupPoses();
            }
        }

        protected virtual void OnValidate()
        {
            if (!Application.isPlaying)
            {
                ConfigVersion++;
                m_Adapter?.Invalidate();
            }
            else if (m_Adapter != null && m_Adapter.IsInitialized)
            {
                Debug.LogWarning(
                    $"{nameof(SingleAgentEnvironment)} on '{name}' was validated in Play Mode "
                        + "while initialized; keeping the active binding. Call SetAgent or restart "
                        + "Play Mode to rebind.",
                    this
                );
            }

            WarnIfConflictingEnvironmentView();
        }
    }
}
