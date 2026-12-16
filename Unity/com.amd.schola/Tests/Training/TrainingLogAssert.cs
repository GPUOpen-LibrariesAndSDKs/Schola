// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Training
{
    /// <summary>
    /// Session handlers log caught exceptions with <see cref="Debug.LogException"/> before
    /// returning <c>ok = false</c>. EditMode tests that assert those failures must expect the log.
    /// </summary>
    static class TrainingLogAssert
    {
        public static void ExpectException(string messagePattern = ".+")
        {
            LogAssert.Expect(LogType.Exception, new Regex(messagePattern));
        }
    }
}
