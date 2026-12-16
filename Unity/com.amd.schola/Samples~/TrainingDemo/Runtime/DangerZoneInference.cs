// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;

namespace AMD.Schola.Samples.TrainingDemo
{
    /// <summary>Runs exported actions through the same environment steps and resets as training.</summary>
    public sealed class DangerZoneInference : MonoBehaviour
    {
        [SerializeField]
        SingleAgentEnvironment m_Environment;

        [SerializeField]
        ModelAsset m_Model;

        [SerializeField, Min(0.01f)]
        float m_StepInterval = 0.05f;
        SentisPolicy m_Policy;
        string m_AgentId;
        Point m_Observations;
        float m_NextStep;
        bool m_ResetPending;
        public ModelAsset Model
        {
            get => m_Model;
            set => m_Model = value;
        }

        public void Configure(SingleAgentEnvironment environment, ModelAsset model)
        {
            m_Environment = environment;
            m_Model = model;
        }

        IScholaEnvironment TrainingEnvironment =>
            m_Environment != null ? m_Environment.AsTrainingEnvironment() : null;

        void Start()
        {
            if (m_Environment == null || m_Model == null)
            {
                Debug.LogError(
                    "Danger Zone: assign Environment and your exported danger-zone ONNX Model to Danger Zone Inference."
                );
                enabled = false;
                return;
            }
            var training = TrainingEnvironment;
            var definition = training.Initialize().Single();
            m_AgentId = definition.Key;
            m_Policy = new SentisPolicy(m_Model, BackendType.CPU);
            if (!m_Policy.Init(definition.Value))
            {
                m_Policy.Dispose();
                m_Policy = null;
                enabled = false;
                return;
            }
            m_Observations = training.Reset()[m_AgentId].Observations;
        }

        void Update()
        {
            if (m_Policy == null || Time.time < m_NextStep)
                return;
            var training = TrainingEnvironment;
            if (m_ResetPending)
            {
                m_Observations = training.Reset()[m_AgentId].Observations;
                m_ResetPending = false;
            }
            if (!m_Policy.Think(m_Observations, out var action))
            {
                enabled = false;
                return;
            }
            var state = training.Step(new Dictionary<string, Point> { [m_AgentId] = action })[
                m_AgentId
            ];
            m_Observations = state.Observations;
            m_ResetPending = state.Terminated || state.Truncated;
            m_NextStep = Time.time + (m_ResetPending ? 1f : m_StepInterval);
        }

        void OnDisable()
        {
            m_Policy?.Dispose();
            m_Policy = null;
        }
    }
}
