// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using UnityEngine;
using UnityEngine.Serialization;

namespace AMD.Schola
{
    public enum TeleportInputMode
    {
        NativeDiscrete,
        SB3Continuous,
    }

    [AddComponentMenu("Schola/Actuators/Teleport Actuator")]
    public sealed class TeleportActuator : MonoBehaviour, IActuator, IPhysicsActuator
    {
        [SerializeField]
        string m_ActionKey = "teleport";

        [SerializeField]
        Rigidbody m_Body;

        [SerializeField]
        ActuatorAxes m_Axes = ActuatorAxes.X | ActuatorAxes.Z;

        [SerializeField]
        TeleportInputMode m_InputMode;

        [SerializeField, Range(0, 0.99f)]
        float m_DeadZone = 0.33f;

        [SerializeField]
        Vector3 m_Step = Vector3.one;

        [
            SerializeField,
            FormerlySerializedAs("m_LocalSpace"),
            Tooltip(
                "Disabled (default): world-space offset. Enabled: offset follows the Rigidbody rotation, or this Transform rotation when no Body is assigned. This is not parent-relative localPosition as in Translate/Position CoordinateSpace.Local."
            )
        ]
        bool m_BodyRelativeOffset;

        [SerializeField]
        bool m_ClearVelocity = true;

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
        public TeleportInputMode InputMode
        {
            get => m_InputMode;
            set => m_InputMode = value;
        }
        public float DeadZone
        {
            get => m_DeadZone;
            set => m_DeadZone = value;
        }
        public Vector3 StepDistance
        {
            get => m_Step;
            set => m_Step = value;
        }

        /// <summary>Use the body/target rotation for action axes, rather than the parent-local position frame.</summary>
        public bool LocalSpace
        {
            get => m_BodyRelativeOffset;
            set => m_BodyRelativeOffset = value;
        }
        public bool ClearVelocity
        {
            get => m_ClearVelocity;
            set => m_ClearVelocity = value;
        }

        public void InitActuator()
        {
            if (m_Body == null)
                m_Body = GetComponentInParent<Rigidbody>();
            Check();
        }

        void Check()
        {
            ActuatorInput.Validate(m_ActionKey, m_DeadZone);
            ActuatorInput.Count(m_Axes);
            if (m_DeadZone >= 1 || !Enum.IsDefined(typeof(TeleportInputMode), m_InputMode))
                throw new ArgumentException("Invalid teleport input mode or dead zone.");
            for (var i = 0; i < 3; i++)
                ActuatorInput.Validate(m_ActionKey, m_Step[i]);
        }

        public Space GetActionSpace()
        {
            Check();
            if (m_InputMode == TeleportInputMode.SB3Continuous)
                return ActuatorInput.Space(m_Axes);
            var space = new MultiDiscreteSpace();
            for (var i = 0; i < ActuatorInput.Count(m_Axes); i++)
                space.High.Add(3);
            return space;
        }

        Vector3 Read(Point action)
        {
            Check();
            if (m_InputMode == TeleportInputMode.SB3Continuous)
            {
                var value = ActuatorInput.Read(action, m_Axes);
                for (var i = 0; i < 3; i++)
                    value[i] =
                        value[i] < -m_DeadZone ? -1
                        : value[i] > m_DeadZone ? 1
                        : 0;
                return value;
            }
            if (
                !(action is MultiDiscretePoint choices)
                || choices.Values.Count != ActuatorInput.Count(m_Axes)
            )
                throw new ArgumentException(
                    "Teleport expects MultiDiscrete categories matching enabled axes. Check Input Mode against the trained model."
                );
            var values = new float[choices.Values.Count];
            for (var i = 0; i < values.Length; i++)
            {
                if (choices.Values[i] < 0 || choices.Values[i] > 2)
                    throw new ArgumentException(
                        "Teleport categories are stay=0, forward=1, backward=2."
                    );
                values[i] =
                    choices.Values[i] == 0 ? 0
                    : choices.Values[i] == 1 ? 1
                    : -1;
            }
            return ActuatorInput.Expand(values, m_Axes);
        }

        public void ValidateAction(Point action)
        {
            Read(action);
        }

        public void TakeAction(Point action)
        {
            var delta = Vector3.Scale(Read(action), m_Step);
            if (m_BodyRelativeOffset)
                delta = (m_Body != null ? m_Body.rotation : transform.rotation) * delta;
            if (m_Body == null)
                transform.position += delta;
            else
            {
                m_Body.position += delta;
                if (m_ClearVelocity && !m_Body.isKinematic)
                {
                    m_Body.linearVelocity = Vector3.zero;
                    m_Body.angularVelocity = Vector3.zero;
                }
            }
        }

        public void ApplyPhysics(float deltaTime) { }

        public void ClearPhysicsAction() { }
    }
}
