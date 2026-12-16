// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using UnityEngine;
using UnityEngine.Serialization;

namespace AMD.Schola
{
    [AddComponentMenu("Schola/Actuators/Movement Actuator")]
    public sealed class MovementActuator : MonoBehaviour, IActuator, IPhysicsActuator
    {
        [SerializeField]
        string m_ActionKey = "movement";

        [SerializeField]
        Rigidbody m_Body;

        [SerializeField]
        ActuatorAxes m_Axes = ActuatorAxes.X | ActuatorAxes.Z;

        [SerializeField, Min(0)]
        float m_Acceleration = 10;

        [
            SerializeField,
            FormerlySerializedAs("m_LocalSpace"),
            Tooltip(
                "Enabled (default): force axes follow the Rigidbody rotation. Disabled: world axes. This is not parent-relative localPosition as in Translate/Position CoordinateSpace.Local."
            )
        ]
        bool m_BodyRelativeAxes = true;
        Vector3 m_Input;

        public string ActionKey
        {
            get => m_ActionKey;
            set => m_ActionKey = value;
        }
        public Rigidbody Body
        {
            get => m_Body != null ? m_Body : GetComponentInParent<Rigidbody>();
            set => m_Body = value;
        }
        public ActuatorAxes Axes
        {
            get => m_Axes;
            set => m_Axes = value;
        }
        public float Acceleration
        {
            get => m_Acceleration;
            set => m_Acceleration = value;
        }

        /// <summary>Use the body/target rotation for action axes, rather than the parent-local position frame.</summary>
        public bool LocalSpace
        {
            get => m_BodyRelativeAxes;
            set => m_BodyRelativeAxes = value;
        }

        public void InitActuator()
        {
            if (m_Body == null)
                m_Body = GetComponentInParent<Rigidbody>();
            Check(true);
            ClearPhysicsAction();
        }

        void Check(bool initializing = false)
        {
            ActuatorInput.Validate(m_ActionKey, m_Acceleration);
            ActuatorInput.Count(m_Axes);
            if (m_Body == null || (initializing && m_Body.isKinematic))
                throw new InvalidOperationException(
                    "Movement Actuator requires an assigned dynamic Rigidbody."
                );
        }

        public Space GetActionSpace() => ActuatorInput.Space(m_Axes);

        public void ValidateAction(Point action)
        {
            Check();
            ActuatorInput.Read(action, m_Axes);
        }

        public void TakeAction(Point action)
        {
            ValidateAction(action);
            m_Input = ActuatorInput.Read(action, m_Axes);
        }

        public void ApplyPhysics(float deltaTime)
        {
            if (m_Body != null && !m_Body.isKinematic)
                m_Body.AddForce(
                    (m_BodyRelativeAxes ? m_Body.rotation * m_Input : m_Input) * m_Acceleration,
                    ForceMode.Acceleration
                );
        }

        public void ClearPhysicsAction() => m_Input = Vector3.zero;
    }
}
