// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Actuator contract mirroring Unreal IScholaActuator:
    /// InitActuator, GetActionSpace, TakeAction.
    /// Implementations assigned to <see cref="ScholaAgent"/> must be MonoBehaviour components.
    /// </summary>
    public interface IActuator
    {
        /// <summary>Key of this actuator's entry in the agent's action DictSpace and DictPoint.</summary>
        string ActionKey { get; }

        void InitActuator();

        Space GetActionSpace();

        /// <summary>
        /// Throws <see cref="System.ArgumentException"/> if <paramref name="action"/> does not fit
        /// this actuator. Must not change the scene, because the agent validates every actuator
        /// before any of them acts.
        /// </summary>
        void ValidateAction(Point action);

        void TakeAction(Point action);
    }
}
