// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using AMD.Schola;
using NUnit.Framework;
using UnityEngine;

namespace AMD.Schola.Tests.Actuators
{
    /// <summary>
    /// US2 AC1/AC2 TranslateActuator tests.
    /// Valid BoxPoint deltas apply to the transform; invalid actions throw clear errors.
    /// </summary>
    public sealed class TranslateActuatorTests
    {
        const float Tolerance = 1e-5f;

        [Test]
        public void TakeAction_ValidBoxPoint_TranslatesTransform()
        {
            var go = new GameObject("TranslateActuator_Valid");
            try
            {
                go.transform.position = new Vector3(1f, 2f, 3f);

                var actuator = go.AddComponent<TranslateActuator>();
                actuator.InitActuator();

                var action = new BoxPoint { Values = { 0.5f, -1f, 2f } };

                actuator.TakeAction(action);

                var expected = new Vector3(1.5f, 1f, 5f);
                Assert.That(go.transform.position.x, Is.EqualTo(expected.x).Within(Tolerance));
                Assert.That(go.transform.position.y, Is.EqualTo(expected.y).Within(Tolerance));
                Assert.That(go.transform.position.z, Is.EqualTo(expected.z).Within(Tolerance));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void TakeAction_WrongPointType_ThrowsClearError()
        {
            var go = new GameObject("TranslateActuator_WrongType");
            try
            {
                var actuator = go.AddComponent<TranslateActuator>();
                actuator.InitActuator();

                var wrong = new DictPoint();

                var ex = Assert.Throws<ArgumentException>(() => actuator.TakeAction(wrong));
                Assert.That(
                    ex.Message,
                    Does.Contain("BoxPoint").IgnoreCase,
                    "Error must mention the expected BoxPoint type"
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void TakeAction_LocalCoordinates_MovesLocalPositionRelativeToParent()
        {
            var parent = new GameObject("TranslateActuator_LocalParent");
            try
            {
                parent.transform.position = new Vector3(10f, 0f, 0f);
                var go = new GameObject("TranslateActuator_LocalChild");
                go.transform.SetParent(parent.transform, false);
                go.transform.localPosition = new Vector3(1f, 0f, 0f);

                var actuator = go.AddComponent<TranslateActuator>();
                actuator.Coordinates = CoordinateSpace.Local;
                actuator.InitActuator();

                actuator.TakeAction(new BoxPoint { Values = { 0.5f, -1f, 2f } });

                Assert.That(go.transform.localPosition.x, Is.EqualTo(1.5f).Within(Tolerance));
                Assert.That(go.transform.localPosition.y, Is.EqualTo(-1f).Within(Tolerance));
                Assert.That(go.transform.localPosition.z, Is.EqualTo(2f).Within(Tolerance));
                Assert.That(go.transform.position.x, Is.EqualTo(11.5f).Within(Tolerance));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(parent);
            }
        }

        [Test]
        public void TakeAction_DefaultCoordinates_MovesWorldPosition()
        {
            var parent = new GameObject("TranslateActuator_WorldParent");
            try
            {
                parent.transform.position = new Vector3(10f, 0f, 0f);
                var go = new GameObject("TranslateActuator_WorldChild");
                go.transform.SetParent(parent.transform, false);
                go.transform.localPosition = new Vector3(1f, 0f, 0f);

                var actuator = go.AddComponent<TranslateActuator>();
                Assert.That(actuator.Coordinates, Is.EqualTo(CoordinateSpace.World));
                actuator.InitActuator();

                actuator.TakeAction(new BoxPoint { Values = { 0.5f, 0f, 0f } });

                Assert.That(go.transform.position.x, Is.EqualTo(11.5f).Within(Tolerance));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(parent);
            }
        }

        [Test]
        public void TakeAction_WrongDimensionCount_ThrowsClearError()
        {
            var go = new GameObject("TranslateActuator_WrongDims");
            try
            {
                var actuator = go.AddComponent<TranslateActuator>();
                actuator.InitActuator();

                var wrong = new BoxPoint { Values = { 1f, 2f } };

                var ex = Assert.Throws<ArgumentException>(() => actuator.TakeAction(wrong));
                Assert.That(
                    ex.Message,
                    Does.Contain("3"),
                    "Error must mention the expected dimension count of 3"
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }
    }
}
