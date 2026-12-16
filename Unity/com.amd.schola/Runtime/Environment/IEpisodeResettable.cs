// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Optional episode-reset callback for stateful <see cref="ISensor"/>,
    /// <see cref="IActuator"/>, or helper components attached to an agent or environment.
    /// Called by <see cref="IScholaEnvironment.Reset"/> after restoring poses and before
    /// collecting initial observations.
    /// </summary>
    public interface IEpisodeResettable
    {
        void OnEpisodeReset();
    }
}
