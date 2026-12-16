// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using AMD.Schola.Training;
using NUnit.Framework;

namespace AMD.Schola.Tests.Training
{
    public sealed class MultiDiscreteWireTests
    {
        [Test]
        public void NestedCategoriesAndValuesRoundTripThroughProtobuf()
        {
            var categories = new MultiDiscreteSpace { High = { 3, 5 } };
            var space = new DictSpace { Spaces = { ["teleport"] = categories } };
            var point = new DictPoint
            {
                Points = { ["teleport"] = new MultiDiscretePoint { Values = { 2, 4 } } },
            };
            TrainingWire.Validate(point, space);
            var protoSpace = ProtoTrainingMapper.ToProtoSpace(TrainingWire.EncodeSpace(space));
            Assert.That(
                protoSpace.DictSpace.Spaces["teleport"].MultiDiscreteSpace.High,
                Is.EqualTo(new[] { 3, 5 })
            );
            var proto = ProtoTrainingMapper.ToProtoPoint(TrainingWire.EncodePoint(point));
            var decoded = (DictPoint)
                TrainingWire.DecodePoint(ProtoTrainingMapper.FromProtoPoint(proto));
            Assert.That(
                ((MultiDiscretePoint)decoded.Points["teleport"]).Values,
                Is.EqualTo(new[] { 2, 4 })
            );
        }

        [Test]
        public void InvalidCategoryOrLengthIsRejected()
        {
            var space = new MultiDiscreteSpace { High = { 3, 5 } };
            Assert.Throws<ArgumentException>(() =>
                TrainingWire.Validate(new MultiDiscretePoint { Values = { 1 } }, space)
            );
            Assert.Throws<ArgumentException>(() =>
                TrainingWire.Validate(new MultiDiscretePoint { Values = { 3, 0 } }, space)
            );
            Assert.Throws<NotSupportedException>(() =>
                TrainingWire.EncodeSpace(new MultiDiscreteSpace { High = { 0 } })
            );
        }
    }
}
