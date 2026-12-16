// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;
using System.Reflection;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// Marker base for user-facing environment views that training hosts can resolve to
    /// <see cref="IScholaEnvironment"/> via <see cref="AsTrainingEnvironment"/>.
    /// </summary>
    public abstract class ScholaEnvironmentComponent : MonoBehaviour
    {
        bool? m_HasSeedOverride;
        bool? m_HasOptionsOverride;

        /// <summary>
        /// Returns the training-facing environment for this view. Single-agent views wrap
        /// themselves in a <see cref="SingleAgentAdapter"/>; multi-agent views return
        /// themselves.
        /// </summary>
        public abstract IScholaEnvironment AsTrainingEnvironment();

        /// <summary>
        /// Optional hook invoked when a trainer supplies a reset seed via
        /// <see cref="IScholaEnvironment.Seed"/>. Override in a subclass to seed randomized resets.
        /// </summary>
        protected virtual void OnSeed(int seed)
        {
            _ = seed;
        }

        /// <summary>
        /// Optional hook invoked when a trainer supplies reset options via
        /// <see cref="IScholaEnvironment.SetOptions"/>. Override in a subclass to apply curriculum
        /// or episode options.
        /// </summary>
        protected virtual void OnSetOptions(IReadOnlyDictionary<string, string> options)
        {
            _ = options;
        }

        /// <summary>
        /// Optional hook invoked during <see cref="IScholaEnvironment.Reset"/> before poses are
        /// restored and episode hooks are reset.
        /// </summary>
        protected virtual void OnBeforeReset() { }

        /// <summary>
        /// Optional hook invoked during <see cref="IScholaEnvironment.Reset"/> after initial
        /// observations and info have been collected.
        /// </summary>
        protected virtual void OnAfterReset(IReadOnlyDictionary<string, InitialAgentState> states)
        {
            _ = states;
        }

        /// <summary>
        /// Optional hook invoked during <see cref="IScholaEnvironment.Step"/> after actions have
        /// been validated and before any agent acts.
        /// </summary>
        protected virtual void OnBeforeStep(IReadOnlyDictionary<string, Point> actions)
        {
            _ = actions;
        }

        /// <summary>
        /// Optional hook invoked during <see cref="IScholaEnvironment.Step"/> after rewards,
        /// episode status, observations, and info have been collected.
        /// </summary>
        protected virtual void OnAfterStep(IReadOnlyDictionary<string, AgentState> states)
        {
            _ = states;
        }

        internal bool HasSeedOverride => m_HasSeedOverride ??= IsOverridden(nameof(OnSeed));

        internal bool HasOptionsOverride =>
            m_HasOptionsOverride ??= IsOverridden(nameof(OnSetOptions));

        internal void NotifySeed(int seed) => OnSeed(seed);

        internal void NotifySetOptions(IReadOnlyDictionary<string, string> options) =>
            OnSetOptions(options);

        internal void NotifyBeforeReset() => OnBeforeReset();

        internal void NotifyAfterReset(IReadOnlyDictionary<string, InitialAgentState> states) =>
            OnAfterReset(states);

        internal void NotifyBeforeStep(IReadOnlyDictionary<string, Point> actions) =>
            OnBeforeStep(actions);

        internal void NotifyAfterStep(IReadOnlyDictionary<string, AgentState> states) =>
            OnAfterStep(states);

        bool IsOverridden(string methodName)
        {
            var method = GetType()
                .GetMethod(methodName, BindingFlags.Instance | BindingFlags.NonPublic);
            return method != null && method.DeclaringType != typeof(ScholaEnvironmentComponent);
        }

        /// <summary>
        /// Logs an error when more than one environment view component is on this
        /// GameObject. Training hosts that fall back to
        /// <c>GetComponent&lt;ScholaEnvironmentComponent&gt;()</c> would otherwise pick
        /// one arbitrarily.
        /// </summary>
        protected void WarnIfConflictingEnvironmentView()
        {
            var views = GetComponents<ScholaEnvironmentComponent>();
            if (views.Length <= 1 || views[0] == this)
            {
                return;
            }

            var single = GetComponent<SingleAgentEnvironment>();
            var multi = GetComponent<MultiAgentEnvironment>();
            if (single != null && multi != null)
            {
                Debug.LogError(
                    $"{nameof(SingleAgentEnvironment)} and {nameof(MultiAgentEnvironment)} "
                        + $"cannot both be on '{name}'. Remove one so training hosts can resolve "
                        + "the environment unambiguously.",
                    this
                );
                return;
            }

            Debug.LogError(
                $"Multiple {nameof(ScholaEnvironmentComponent)} components cannot be on '{name}'. "
                    + "Remove all but one so training hosts can resolve the environment unambiguously.",
                this
            );
        }
    }
}
