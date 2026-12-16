// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>Independent categorical choices, each in [0, High[i]).</summary>
    public sealed class MultiDiscreteSpace : Space
    {
        public List<int> High { get; set; } = new List<int>();
    }
}
