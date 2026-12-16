// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

namespace AMD.Schola
{
    /// <summary>
    /// Optional callback for components that consume reset seeds forwarded from
    /// <see cref="IScholaEnvironment.Seed"/>.
    /// </summary>
    public interface ISeedable
    {
        void OnSeed(int seed);
    }
}
