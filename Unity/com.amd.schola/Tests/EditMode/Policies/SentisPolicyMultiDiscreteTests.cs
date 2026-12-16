// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Policies
{
    public sealed class SentisPolicyMultiDiscreteTests
    {
        [Test]
        public void IntegerOutputsDecodeAndValidateEveryCategory()
        {
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(
                "Packages/com.amd.schola/Tests/EditMode/Policies/TestModels/multi_discrete.onnx"
            );
            using (var policy = new SentisPolicy(asset))
            {
                var box = new BoxSpace
                {
                    Dimensions = { new BoxSpaceDimension(), new BoxSpaceDimension() },
                };
                Assert.That(
                    policy.Init(
                        new InteractionDefinition(
                            new DictSpace { Spaces = { ["obs"] = box } },
                            new DictSpace
                            {
                                Spaces =
                                {
                                    ["teleport"] = new MultiDiscreteSpace { High = { 3, 3 } },
                                },
                            }
                        )
                    ),
                    Is.True
                );
                var observation = new DictPoint
                {
                    Points = { ["obs"] = new BoxPoint { Values = { 1, 2 } } },
                };
                Assert.That(policy.Think(observation, out var actions), Is.True);
                Assert.That(
                    ((MultiDiscretePoint)((DictPoint)actions).Points["teleport"]).Values,
                    Is.EqualTo(new[] { 1, 2 })
                );
                ((BoxPoint)observation.Points["obs"]).Values[1] = 3;
                LogAssert.Expect(
                    LogType.Error,
                    "Output 'teleport' does not match its MultiDiscrete categories."
                );
                Assert.That(policy.Think(observation, out _), Is.False);
            }
        }
    }
}
