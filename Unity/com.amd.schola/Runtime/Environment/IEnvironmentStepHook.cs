// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Optional per-step hook invoked once after every stepped agent has applied its action
    /// and before rewards, episode status, and observations are collected.
    /// </summary>
    public interface IEnvironmentStepHook
    {
        void OnAfterActions();
    }
}
