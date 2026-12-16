// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace AMD.Schola.Training
{
    /// <summary>Routes one main-thread request to an ordered set of environment sessions.</summary>
    public sealed class TrainingBatchSession : IDisposable
    {
        readonly IScholaEnvironment[] m_Environments;
        readonly float m_PhysicsDeltaTime;
        readonly int m_PhysicsSubsteps;
        PhysicsStepCoordinator m_Physics;
        readonly TrainingSession[] m_Sessions;
        readonly TrainingAgentState[][] m_CompletedStates;
        bool m_NeedsReset = true;
        bool m_Started;
        int m_AutoReset;

        public TrainingBatchSession(
            IReadOnlyList<IScholaEnvironment> environments,
            float physicsDeltaTime = 0,
            int physicsSubsteps = 1
        )
        {
            if (environments == null || environments.Count == 0)
                throw new ArgumentException(
                    "Register at least one environment.",
                    nameof(environments)
                );
            if (
                float.IsNaN(physicsDeltaTime)
                || float.IsInfinity(physicsDeltaTime)
                || physicsDeltaTime < 0
                || physicsDeltaTime > 1
                || physicsSubsteps < 1
                || physicsSubsteps > 100
            )
                throw new ArgumentOutOfRangeException(nameof(physicsDeltaTime));
            if (physicsDeltaTime > 0 && environments.Any(e => !(e is IPhasedScholaEnvironment)))
                throw new ArgumentException(
                    "Dedicated physics requires IPhasedScholaEnvironment. Use a built-in environment or implement the phased contract."
                );
            m_Environments = environments.ToArray();
            m_PhysicsDeltaTime = physicsDeltaTime;
            m_PhysicsSubsteps = physicsSubsteps;
            m_Sessions = new TrainingSession[environments.Count];
            m_CompletedStates = new TrainingAgentState[environments.Count][];
            for (var i = 0; i < environments.Count; i++)
                m_Sessions[i] = new TrainingSession(environments[i]);
        }

        public TrainingResponse Handle(TrainingRequest request)
        {
            if (request?.command == "step" && m_Physics != null)
                return HandlePhysicsStep(request);
            if (request?.command == "start")
                Dispose();
            var result = HandleLegacy(request);
            if (request?.command == "start" && result.ok)
            {
                try
                {
                    if (m_PhysicsDeltaTime > 0)
                        m_Physics = new PhysicsStepCoordinator(
                            m_Environments.Cast<IPhasedScholaEnvironment>()
                        );
                    else if (
                        m_Environments
                            .OfType<IPhasedScholaEnvironment>()
                            .Any(e => e.RequiresPhysicsStepping)
                    )
                        throw new InvalidOperationException(
                            "Enable Dedicated Physics on the training server for Rigidbody actuators."
                        );
                }
                catch (Exception error)
                {
                    m_Started = false;
                    m_NeedsReset = true;
                    Debug.LogException(error);
                    return new TrainingResponse { ok = false, error = error.Message };
                }
            }
            if (request?.command == "close")
                Dispose();
            return result;
        }

        public void Dispose()
        {
            var physics = m_Physics;
            m_Physics = null;
            m_Started = false;
            m_NeedsReset = true;
            physics?.Dispose();
        }

        TrainingResponse HandlePhysicsStep(TrainingRequest request)
        {
            try
            {
                if (!m_Started || m_NeedsReset)
                    throw new InvalidOperationException(
                        "Start and reset all environments before stepping."
                    );
                var entries = request.environments;
                if (m_Sessions.Length == 1 && (entries == null || entries.Length == 0))
                    entries = new[]
                    {
                        new TrainingEnvironmentRequest { id = 0, actions = request.actions },
                    };
                if (entries == null || entries.Length != m_Sessions.Length)
                    throw new ArgumentException("Supply one entry per registered environment.");
                for (var i = 0; i < entries.Length; i++)
                {
                    if (entries[i] == null || entries[i].id != i)
                        throw new ArgumentException(
                            "Environment ids must match registration order."
                        );
                    if (m_CompletedStates[i] == null)
                        m_Sessions[i].PreparePhysicsStep(entries[i].actions);
                }
                var active = new List<IPhasedScholaEnvironment>();
                for (var i = 0; i < entries.Length; i++)
                    if (m_CompletedStates[i] == null && m_Sessions[i].BeginPhysicsStep())
                        active.Add(m_Sessions[i].PhasedEnvironment);
                m_Physics.Step(active, m_PhysicsDeltaTime, m_PhysicsSubsteps);
                var results = new TrainingResponse[m_Sessions.Length];
                // All terminal observations must be captured before any SAME_STEP reset.
                for (var i = 0; i < results.Length; i++)
                    results[i] =
                        m_CompletedStates[i] != null
                            ? new TrainingResponse { states = CopyStates(m_CompletedStates[i]) }
                            : m_Sessions[i].CollectPhysicsStep();
                for (var i = 0; i < results.Length; i++)
                {
                    if (m_CompletedStates[i] != null)
                        continue;
                    m_Sessions[i].FinishPhysicsStep(results[i]);
                    if (m_AutoReset == 2 && m_Sessions[i].IsCompleted)
                        m_CompletedStates[i] = CopyStates(results[i].states);
                }
                if (
                    m_Sessions.Length == 1
                    && (request.environments == null || request.environments.Length == 0)
                )
                {
                    results[0].environmentCount = 1;
                    return results[0];
                }
                return new TrainingResponse
                {
                    environmentCount = results.Length,
                    environments = results
                        .Select(
                            (r, i) =>
                                new TrainingEnvironmentResponse
                                {
                                    id = i,
                                    states = r.states,
                                    hasInitial = r.hasInitial,
                                    initialStates = r.initialStates,
                                }
                        )
                        .ToArray(),
                };
            }
            catch (Exception error)
            {
                m_NeedsReset = true;
                foreach (var session in m_Sessions)
                {
                    session.RequireReset();
                    session.PhasedEnvironment.SetActiveAgents(Array.Empty<string>());
                }
                Debug.LogException(error);
                return new TrainingResponse { ok = false, error = error.Message };
            }
        }

        TrainingResponse HandleLegacy(TrainingRequest request)
        {
            try
            {
                if (request == null)
                    throw new ArgumentNullException(nameof(request));
                switch (request.command)
                {
                    case "start":
                        m_Started = false;
                        if (request.autoreset < 0 || request.autoreset > 2)
                            throw new ArgumentException("Unknown autoreset mode.");
                        break;
                    case "close":
                        m_Started = false;
                        break;
                    case "definition":
                    case "reset":
                    case "step":
                        if (!m_Started)
                            throw new InvalidOperationException(
                                "Start every environment successfully first."
                            );
                        break;
                    default:
                        throw new ArgumentException("Unknown training command.");
                }
                // Keep the single-environment request shape usable, including JsonUtility's empty arrays.
                if (
                    m_Sessions.Length == 1
                    && (request.environments == null || request.environments.Length == 0)
                )
                {
                    if (request.command == "step" && m_NeedsReset)
                        throw new InvalidOperationException(
                            "Reset all environments before stepping."
                        );
                    var single = m_Sessions[0].Handle(request);
                    if (!single.ok)
                        m_NeedsReset = true;
                    else
                        UpdateLifecycle(request);
                    single.environmentCount = 1;
                    return single;
                }

                var entries =
                    request.command == "step" || request.command == "reset"
                        ? request.environments
                        : null;
                if (request.command == "step" || request.command == "reset")
                {
                    if (entries == null || entries.Length != m_Sessions.Length)
                        throw new ArgumentException("Supply one entry per registered environment.");
                    for (var i = 0; i < entries.Length; i++)
                    {
                        if (entries[i] == null || entries[i].id != i)
                            throw new ArgumentException(
                                "Environment ids must match registration order."
                            );
                        var options = new HashSet<string>(StringComparer.Ordinal);
                        foreach (var option in entries[i].options ?? Array.Empty<TrainingEntry>())
                        {
                            if (option == null || option.key == null || !options.Add(option.key))
                                throw new ArgumentException(
                                    $"Invalid reset options for environment {i}."
                                );
                        }
                    }
                }
                if (request.command == "step")
                {
                    if (m_NeedsReset)
                        throw new InvalidOperationException(
                            "Reset all environments before stepping."
                        );
                    for (var i = 0; i < m_Sessions.Length; i++)
                    {
                        // Like Unreal, a completed environment stays frozen in DISABLED
                        // mode while the remaining environments continue stepping.
                        if (m_CompletedStates[i] == null)
                            m_Sessions[i].ValidateStep(entries[i].actions);
                    }
                }

                var response = new TrainingResponse
                {
                    environmentCount = m_Sessions.Length,
                    environments = new TrainingEnvironmentResponse[m_Sessions.Length],
                };
                for (var i = 0; i < m_Sessions.Length; i++)
                {
                    if (request.command == "step" && m_CompletedStates[i] != null)
                    {
                        response.environments[i] = new TrainingEnvironmentResponse
                        {
                            id = i,
                            states = CopyStates(m_CompletedStates[i]),
                        };
                        continue;
                    }
                    var entry = entries == null ? null : entries[i];
                    var result = m_Sessions[i]
                        .Handle(
                            new TrainingRequest
                            {
                                command = request.command,
                                autoreset = request.autoreset,
                                hasSeed = entry?.hasSeed ?? false,
                                seed = entry?.seed ?? 0,
                                options = entry?.options,
                                actions = entry?.actions,
                            }
                        );
                    if (!result.ok)
                    {
                        // TrainingSession already logged the root exception.
                        m_NeedsReset = true;
                        return new TrainingResponse
                        {
                            ok = false,
                            error = $"Environment {i}: {result.error}",
                        };
                    }
                    if (request.command == "step" && m_AutoReset == 2 && m_Sessions[i].IsCompleted)
                        m_CompletedStates[i] = CopyStates(result.states);
                    response.environments[i] = new TrainingEnvironmentResponse
                    {
                        id = i,
                        agents = result.agents,
                        states = result.states,
                        hasInitial = result.hasInitial,
                        initialStates = result.initialStates,
                    };
                }
                UpdateLifecycle(request);
                return response;
            }
            catch (Exception error)
            {
                m_NeedsReset = true;
                Debug.LogException(error);
                return new TrainingResponse { ok = false, error = error.Message };
            }
        }

        void UpdateLifecycle(TrainingRequest request)
        {
            if (request.command == "reset")
                m_NeedsReset = false;
            else if (request.command == "start" || request.command == "close")
            {
                m_NeedsReset = true;
                m_Started = request.command == "start";
                m_AutoReset = request.autoreset;
            }
            else
                return;
            Array.Clear(m_CompletedStates, 0, m_CompletedStates.Length);
        }

        static TrainingAgentState[] CopyStates(TrainingAgentState[] states)
        {
            return Array.ConvertAll(
                states,
                state => new TrainingAgentState
                {
                    id = state.id,
                    observations = TrainingWire.EncodePoint(
                        TrainingWire.DecodePoint(state.observations)
                    ),
                    reward = state.reward,
                    terminated = state.terminated,
                    truncated = state.truncated,
                    info = Array.ConvertAll(
                        state.info ?? Array.Empty<TrainingEntry>(),
                        entry => new TrainingEntry { key = entry.key, value = entry.value }
                    ),
                }
            );
        }
    }
}
