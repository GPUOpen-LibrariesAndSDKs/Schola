// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>One integer category per MultiDiscrete dimension.</summary>
    public sealed class MultiDiscretePoint : Point
    {
        public List<int> Values { get; set; } = new List<int>();
    }
}
