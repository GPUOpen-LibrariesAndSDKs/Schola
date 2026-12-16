// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Collections.Generic;

namespace AMD.Schola
{
    /// <summary>
    /// Optional callback for components that consume reset options forwarded from
    /// <see cref="IScholaEnvironment.SetOptions"/>.
    /// </summary>
    public interface IEnvironmentOptions
    {
        void OnSetOptions(IReadOnlyDictionary<string, string> options);
    }
}
