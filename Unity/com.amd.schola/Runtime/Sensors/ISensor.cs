// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Sensor contract mirroring Unreal IScholaSensor:
    /// InitSensor, GetObservationSpace, CollectObservations.
    /// Implementations assigned to <see cref="ScholaAgent"/> must be MonoBehaviour components.
    /// </summary>
    public interface ISensor
    {
        /// <summary>Key of this sensor's entry in the agent's observation DictSpace and DictPoint.</summary>
        string ObservationKey { get; }

        void InitSensor();

        Space GetObservationSpace();

        Point CollectObservations();
    }
}
