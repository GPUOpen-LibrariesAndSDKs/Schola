// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using UnityEngine;
using UnityEngine.Serialization;

namespace AMD.Schola
{
    [AddComponentMenu("Schola/Actuators/Rotation Actuator")]
    public sealed class RotationActuator : MonoBehaviour, IActuator, IPhysicsActuator
    {
        [SerializeField]
        string m_ActionKey = "rotation";

        [SerializeField]
        Rigidbody m_Body;

        [
            SerializeField,
            Tooltip("Optional non-physics aim target. Leave empty for Rigidbody rotation.")
        ]
        Transform m_AimTarget;

        [SerializeField]
        ActuatorAxes m_Axes = ActuatorAxes.Y;

        [SerializeField, Min(0), Tooltip("Body: degrees/s². Aim Transform: degrees per decision.")]
        float m_Scale = 90;

        [
            SerializeField,
            FormerlySerializedAs("m_LocalSpace"),
            Tooltip(
                "Enabled (default): torque follows Rigidbody rotation, or aim rotation uses the Aim Target own axes. Disabled: world axes. This is not the parent frame used by Translate/Position CoordinateSpace.Local."
            )
        ]
        bool m_TargetRelativeAxes = true;
        Vector3 m_Input;

        public string ActionKey
        {
            get => m_ActionKey;
            set => m_ActionKey = value;
        }
        public Rigidbody Body
        {
            get =>
                m_AimTarget != null
                    ? null
                    : (m_Body != null ? m_Body : GetComponentInParent<Rigidbody>());
            set => m_Body = value;
        }
        public Transform AimTarget
        {
            get => m_AimTarget;
            set => m_AimTarget = value;
        }
        public ActuatorAxes Axes
        {
            get => m_Axes;
            set => m_Axes = value;
        }
        public float Scale
        {
            get => m_Scale;
            set => m_Scale = value;
        }

        /// <summary>Use the body/target rotation for action axes, rather than the parent-local position frame.</summary>
        public bool LocalSpace
        {
            get => m_TargetRelativeAxes;
            set => m_TargetRelativeAxes = value;
        }

        public void InitActuator()
        {
            if (m_Body == null && m_AimTarget == null)
                m_Body = GetComponentInParent<Rigidbody>();
            Check(true);
            ClearPhysicsAction();
        }

        void Check(bool initializing = false)
        {
            ActuatorInput.Validate(m_ActionKey, m_Scale);
            ActuatorInput.Count(m_Axes);
            if (m_AimTarget != null)
            {
                if (
                    m_AimTarget.GetComponentInParent<Rigidbody>() is Rigidbody body
                    && !body.isKinematic
                    && m_AimTarget == body.transform
                )
                    throw new InvalidOperationException(
                        "Use the Rigidbody target to rotate a dynamic physics body."
                    );
            }
            else if (m_Body == null || (initializing && m_Body.isKinematic))
                throw new InvalidOperationException(
                    "Assign a dynamic Rigidbody or a non-physics Aim Target."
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
            if (m_AimTarget != null)
                m_AimTarget.Rotate(
                    m_Input * m_Scale,
                    m_TargetRelativeAxes ? UnityEngine.Space.Self : UnityEngine.Space.World
                );
        }

        public void ApplyPhysics(float deltaTime)
        {
            if (Body != null && !Body.isKinematic)
                Body.AddTorque(
                    (m_TargetRelativeAxes ? Body.rotation * m_Input : m_Input)
                        * (m_Scale * Mathf.Deg2Rad),
                    ForceMode.Acceleration
                );
        }

        public void ClearPhysicsAction() => m_Input = Vector3.zero;
    }
}
