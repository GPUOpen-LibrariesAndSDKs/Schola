// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// Scene-backed sensor that reads the position into a fixed-length BoxPoint (x, y, z).
    /// Uses world position by default; set <see cref="Coordinates"/> to Local for parent-relative position.
    /// </summary>
    [AddComponentMenu("Schola/Sensors/Position Sensor")]
    public sealed class PositionSensor : MonoBehaviour, ISensor
    {
        const int DimensionCount = 3;

        [SerializeField]
        string m_ObservationKey = "position";

        [
            SerializeField,
            Tooltip("World reads transform.position. Local reads transform.localPosition.")
        ]
        CoordinateSpace m_Coordinates = CoordinateSpace.World;

        /// <summary>
        /// Stable dict key used when an agent aggregates this sensor.
        /// </summary>
        public string ObservationKey
        {
            get => m_ObservationKey;
            set => m_ObservationKey = value;
        }

        /// <summary>Frame the position is read in. Defaults to <see cref="CoordinateSpace.World"/>.</summary>
        public CoordinateSpace Coordinates
        {
            get => m_Coordinates;
            set => m_Coordinates = value;
        }

        public void InitSensor()
        {
            if (string.IsNullOrEmpty(m_ObservationKey))
            {
                Debug.LogWarning(
                    $"{nameof(PositionSensor)} on '{name}' has an empty {nameof(ObservationKey)}.",
                    this
                );
            }
        }

        public Space GetObservationSpace()
        {
            var space = new BoxSpace();
            for (var i = 0; i < DimensionCount; i++)
            {
                space.Dimensions.Add(new BoxSpaceDimension());
            }

            return space;
        }

        public Point CollectObservations()
        {
            var position =
                m_Coordinates == CoordinateSpace.Local
                    ? transform.localPosition
                    : transform.position;
            return new BoxPoint { Values = { position.x, position.y, position.z } };
        }
    }
}
