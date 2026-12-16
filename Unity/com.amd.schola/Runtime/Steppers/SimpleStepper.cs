// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// Synchronous stepper. Each <see cref="Step"/> runs the whole observe, think, act cycle
    /// on the calling thread, so the caller waits while the policy runs. Suitable for small models.
    /// </summary>
    public sealed class SimpleStepper : IStepper
    {
        List<IAgent> m_Agents;
        IPolicy m_Policy;

        public bool Init(IReadOnlyList<IAgent> agents, IPolicy policy)
        {
            m_Agents = null;
            m_Policy = null;

            if (agents == null || agents.Count == 0)
            {
                Debug.LogError($"{nameof(SimpleStepper)}.Init(): No agents provided.");
                return false;
            }

            // Our own copy, so the caller changing their list later cannot break Step.
            var agentCopy = new List<IAgent>(agents);

            for (var i = 0; i < agentCopy.Count; i++)
            {
                if (!IsAlive(agentCopy[i]))
                {
                    Debug.LogError(
                        $"{nameof(SimpleStepper)}.Init(): Agent {i} is null or destroyed."
                    );
                    return false;
                }
            }

            if (policy == null)
            {
                Debug.LogError($"{nameof(SimpleStepper)}.Init(): No policy provided.");
                return false;
            }

            // Sensors and actuators must be initialised before their spaces are read.
            foreach (var agent in agentCopy)
            {
                if (agent is ScholaAgent scholaAgent)
                {
                    scholaAgent.Init();
                }
            }

            // All agents share one policy, so the first agent's spaces stand for all of them.
            var definition = new InteractionDefinition(
                agentCopy[0].Define(),
                agentCopy[0].DefineActionSpace()
            );
            if (!policy.Init(definition))
            {
                Debug.LogError(
                    $"{nameof(SimpleStepper)}.Init(): Policy could not be initialised for these agents."
                );
                return false;
            }

            m_Agents = agentCopy;
            m_Policy = policy;
            return true;
        }

        public bool Step()
        {
            if (m_Agents == null || m_Policy == null)
            {
                Debug.LogError(
                    $"{nameof(SimpleStepper)}.Step(): Init must succeed before Step can run."
                );
                return false;
            }

            // Drop agents whose GameObject was destroyed since the last step (killed, respawned,
            // scene change). Done before observing so observations and actions stay aligned.
            if (m_Agents.RemoveAll(agent => !IsAlive(agent)) > 0)
            {
                Debug.LogWarning($"{nameof(SimpleStepper)}.Step(): Removed destroyed agent(s).");
            }

            if (m_Agents.Count == 0)
            {
                Debug.LogError($"{nameof(SimpleStepper)}.Step(): All agents were destroyed.");
                return false;
            }

            // 1. Every agent looks at the world before anyone acts, so they all see the same state.
            var observations = new List<Point>(m_Agents.Count);
            foreach (var agent in m_Agents)
            {
                observations.Add(agent.Observe());
            }

            // 2. The policy decides an action for each observation. If any decision fails,
            //    nobody acts this step.
            var actions = new List<Point>(m_Agents.Count);
            for (var i = 0; i < m_Agents.Count; i++)
            {
                if (!m_Policy.Think(observations[i], out var action))
                {
                    Debug.LogError(
                        $"{nameof(SimpleStepper)}.Step(): Policy failed to think for agent {i}."
                    );
                    return false;
                }
                actions.Add(action);
            }

            // Validate the whole decision batch before any agent changes the scene.
            for (var i = 0; i < m_Agents.Count; i++)
                if (m_Agents[i] is ScholaAgent scholaAgent)
                    scholaAgent.ValidateAction(actions[i]);

            // 3. Hand each agent the action that was chosen for it.
            for (var i = 0; i < m_Agents.Count; i++)
            {
                if (m_Agents[i] is ScholaAgent scholaAgent)
                    scholaAgent.ActValidated(actions[i]);
                else
                    m_Agents[i].Act(actions[i]);
            }

            return true;
        }

        // Unity overloads == on UnityEngine.Object so a destroyed object compares equal to null.
        // Through the IAgent interface that overload is skipped, so test the Unity object directly.
        static bool IsAlive(IAgent agent)
        {
            if (agent is UnityEngine.Object unityObject)
            {
                return unityObject != null;
            }

            return agent != null;
        }
    }
}
