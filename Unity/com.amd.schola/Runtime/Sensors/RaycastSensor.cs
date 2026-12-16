// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace AMD.Schola
{
    /// <summary>Per ray: tracked tag flags, hit flag, normalized distance. Misses are all zero.</summary>
    [AddComponentMenu("Schola/Sensors/Raycast Sensor")]
    public sealed class RaycastSensor : MonoBehaviour, ISensor
    {
        [SerializeField]
        string m_ObservationKey = "rays";

        [SerializeField, Range(1, 4096)]
        int m_RayCount = 5;

        [SerializeField, Range(0, 360)]
        float m_Spread = 90;

        [SerializeField, Min(0.001f)]
        float m_MaxDistance = 20;

        [SerializeField]
        LayerMask m_Layers = ~0;

        [SerializeField]
        QueryTriggerInteraction m_Triggers = QueryTriggerInteraction.Ignore;

        [SerializeField]
        string[] m_TrackedTags = Array.Empty<string>();
        RaycastHit[] m_Hits = new RaycastHit[32];
        string m_Layout;

        public string ObservationKey
        {
            get => m_ObservationKey;
            set => m_ObservationKey = value;
        }
        public int RayCount
        {
            get => m_RayCount;
            set => m_RayCount = value;
        }
        public float Spread
        {
            get => m_Spread;
            set => m_Spread = value;
        }
        public float MaxDistance
        {
            get => m_MaxDistance;
            set => m_MaxDistance = value;
        }
        public LayerMask Layers
        {
            get => m_Layers;
            set => m_Layers = value;
        }
        public QueryTriggerInteraction Triggers
        {
            get => m_Triggers;
            set => m_Triggers = value;
        }
        public string[] TrackedTags
        {
            get => m_TrackedTags;
            set => m_TrackedTags = value ?? Array.Empty<string>();
        }
        string Layout =>
            m_ObservationKey + ":" + m_RayCount + ":" + string.Join("\n", m_TrackedTags);

        public void InitSensor()
        {
            m_Layout = null;
            Validate();
            RequirePhysicsScene();
            m_Layout = Layout;
        }

        void Validate()
        {
            if (
                string.IsNullOrWhiteSpace(m_ObservationKey)
                || m_RayCount < 1
                || m_RayCount > 4096
                || !float.IsFinite(m_Spread)
                || m_Spread < 0
                || m_Spread > 360
                || !float.IsFinite(m_MaxDistance)
                || m_MaxDistance <= 0
                || m_TrackedTags == null
                || m_TrackedTags.Any(string.IsNullOrWhiteSpace)
                || m_TrackedTags.Distinct().Count() != m_TrackedTags.Length
            )
                throw new ArgumentException(
                    "Raycast Sensor requires a key, valid ray count/spread/range and unique non-empty tracked tags."
                );
            if (m_Layout != null && m_Layout != Layout)
                throw new InvalidOperationException(
                    "Raycast layout changed. Reinitialize before starting a new training session."
                );
        }

        public Space GetObservationSpace()
        {
            Validate();
            var space = new BoxSpace();
            for (var i = 0; i < m_RayCount * (m_TrackedTags.Length + 2); i++)
                space.Dimensions.Add(new BoxSpaceDimension(0, 1));
            return space;
        }

        public Point CollectObservations()
        {
            Validate();
            var scene = RequirePhysicsScene();
            Physics.SyncTransforms();
            var point = new BoxPoint();
            var owner = GetComponentInParent<ScholaAgent>();
            for (var i = 0; i < m_RayCount; i++)
            {
                var hit = Cast(scene, Direction(i), owner);
                foreach (var tag in m_TrackedTags)
                    point.Values.Add(hit.collider != null && hit.collider.tag == tag ? 1 : 0);
                point.Values.Add(hit.collider != null ? 1 : 0);
                point.Values.Add(
                    hit.collider != null ? Mathf.Clamp01(hit.distance / m_MaxDistance) : 0
                );
            }
            return point;
        }

        Vector3 Direction(int i)
        {
            var angle =
                m_RayCount == 1 ? 0
                : m_Spread >= 360 ? -180 + 360f * i / m_RayCount
                : -m_Spread / 2 + m_Spread * i / (m_RayCount - 1);
            return transform.rotation * (Quaternion.Euler(0, angle, 0) * Vector3.forward);
        }

        PhysicsScene RequirePhysicsScene()
        {
            if (!gameObject.scene.IsValid() || !gameObject.scene.isLoaded)
                throw new InvalidOperationException(
                    "Raycast Sensor requires a loaded scene with valid 3D physics. Instantiate prefab assets in a loaded scene before initializing or collecting observations."
                );
            var scene = gameObject.scene.GetPhysicsScene();
            if (!scene.IsValid())
                throw new InvalidOperationException(
                    "Raycast Sensor physics scene is invalid. Load a scene with valid 3D physics before collecting observations."
                );
            return scene;
        }

        RaycastHit Cast(PhysicsScene scene, Vector3 direction, ScholaAgent owner)
        {
            int count;
            while (
                (
                    count = scene.Raycast(
                        transform.position,
                        direction,
                        m_Hits,
                        m_MaxDistance,
                        m_Layers,
                        m_Triggers
                    )
                ) == m_Hits.Length
            )
                Array.Resize(ref m_Hits, checked(m_Hits.Length * 2));
            var nearest = new RaycastHit();
            var distance = float.PositiveInfinity;
            for (var i = 0; i < count; i++)
            {
                var collider = m_Hits[i].collider;
                if (
                    collider == null
                    || (
                        owner != null
                            ? collider.GetComponentInParent<ScholaAgent>() == owner
                            : collider.transform.IsChildOf(transform)
                    )
                )
                    continue;
                if (
                    owner != null
                    && collider.attachedRigidbody != null
                    && owner
                        .EffectiveActuators()
                        .OfType<IPhysicsActuator>()
                        .Any(a => a.Body == collider.attachedRigidbody)
                )
                    continue;
                if (m_Hits[i].distance < distance)
                {
                    distance = m_Hits[i].distance;
                    nearest = m_Hits[i];
                }
            }
            return nearest;
        }

        void OnDrawGizmosSelected()
        {
            if (
                m_RayCount < 1
                || m_RayCount > 4096
                || !float.IsFinite(m_MaxDistance)
                || m_MaxDistance <= 0
            )
                return;
            if (!gameObject.scene.IsValid() || !gameObject.scene.isLoaded)
                return;
            var scene = gameObject.scene.GetPhysicsScene();
            if (!scene.IsValid())
                return;
            Physics.SyncTransforms();
            var owner = GetComponentInParent<ScholaAgent>();
            for (var i = 0; i < m_RayCount; i++)
            {
                var direction = Direction(i);
                var hit = Cast(scene, direction, owner);
                Gizmos.color = hit.collider != null ? Color.red : Color.green;
                Gizmos.DrawRay(
                    transform.position,
                    direction * (hit.collider != null ? hit.distance : m_MaxDistance)
                );
            }
        }
    }
}
