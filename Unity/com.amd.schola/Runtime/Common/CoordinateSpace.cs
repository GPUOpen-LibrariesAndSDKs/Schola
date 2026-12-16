// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Transform frame a sensor reads from or an actuator writes to.
    /// </summary>
    public enum CoordinateSpace
    {
        /// <summary>Scene coordinates (<c>transform.position</c>). The default.</summary>
        World = 0,

        /// <summary>Relative to the parent (<c>transform.localPosition</c>). Use for agents that move with a parent.</summary>
        Local = 1,
    }
}
