// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;

namespace AMD.Schola.Tests.Sensors
{
    public sealed class RaycastSensorObservationTests
    {
        GameObject m_Root,
            m_Wall;
        RaycastSensor m_Sensor;

        [SetUp]
        public void Setup()
        {
            m_Root = new GameObject("rays");
            m_Root.transform.position = new Vector3(2500, 1000, 2500);
            m_Root.AddComponent<ScholaAgent>();
            m_Sensor = m_Root.AddComponent<RaycastSensor>();
            m_Sensor.RayCount = 1;
            m_Sensor.MaxDistance = 10;
            m_Wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
            m_Wall.transform.position = m_Root.transform.position + Vector3.forward * 5;
            m_Sensor.InitSensor();
        }

        [TearDown]
        public void Cleanup()
        {
            UnityEngine.Object.DestroyImmediate(m_Root);
            UnityEngine.Object.DestroyImmediate(m_Wall);
        }

        BoxPoint Observe() => (BoxPoint)m_Sensor.CollectObservations();

        [Test]
        public void HitDistanceAndMissAreNormalized()
        {
            Assert.That(Observe().Values, Is.EqualTo(new[] { 1f, 0.45f }).Within(0.001));
            m_Sensor.MaxDistance = 2;
            Assert.That(Observe().Values, Is.EqualTo(new[] { 0f, 0f }));
        }

        [Test]
        public void ClosestExternalHitWinsAfterSelfColliderExclusion()
        {
            var self = GameObject.CreatePrimitive(PrimitiveType.Cube);
            self.transform.SetParent(m_Root.transform, false);
            self.transform.localPosition = Vector3.forward * 2;
            Assert.That(Observe().Values[1], Is.EqualTo(0.45).Within(0.001));
            var nearer = GameObject.CreatePrimitive(PrimitiveType.Cube);
            try
            {
                nearer.transform.position = m_Root.transform.position + Vector3.forward * 3;
                Assert.That(Observe().Values[1], Is.EqualTo(0.25).Within(0.001));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(nearer);
            }
        }

        [Test]
        public void ShadowedExternalBodyIsNotExcludedAsSelf()
        {
            var wallBody = m_Wall.AddComponent<Rigidbody>();
            wallBody.useGravity = false;
            var ownBody = m_Root.AddComponent<Rigidbody>();
            ownBody.useGravity = false;
            var external = m_Root.AddComponent<MovementActuator>();
            external.Body = wallBody;
            var winner = m_Root.AddComponent<MovementActuator>();
            winner.Body = ownBody;
            var agent = m_Root.GetComponent<ScholaAgent>();
            agent.SetActuators(new IActuator[] { external, winner });
            Assert.That(Observe().Values[1], Is.EqualTo(.45f).Within(.001));
            agent.SetActuators(new IActuator[] { winner, external });
            Assert.That(
                Observe().Values[0],
                Is.Zero,
                "Only the effective actuator owns the external body."
            );
        }

        [Test]
        public void LayersTriggersAndTagsAreExplicit()
        {
            m_Wall.layer = 2;
            m_Sensor.Layers = 1 << 0;
            Assert.That(Observe().Values[0], Is.Zero);
            m_Sensor.Layers = 1 << 2;
            m_Wall.GetComponent<Collider>().isTrigger = true;
            Assert.That(Observe().Values[0], Is.Zero);
            m_Sensor.Triggers = QueryTriggerInteraction.Collide;
            m_Sensor.TrackedTags = new[] { "Player", "Untagged" };
            m_Sensor.InitSensor();
            Assert.That(Observe().Values, Is.EqualTo(new[] { 0f, 1f, 1f, 0.45f }).Within(0.001));
        }

        [Test]
        public void RotatedSensorAndMovedColliderUseFreshTransforms()
        {
            m_Root.transform.rotation = Quaternion.Euler(0, 90, 0);
            Assert.That(Observe().Values[0], Is.Zero);
            m_Wall.transform.position = m_Root.transform.position + Vector3.right * 4;
            Assert.That(Observe().Values[1], Is.EqualTo(0.35).Within(0.001));
        }

        [TestCase(1, 0)]
        [TestCase(5, 90)]
        [TestCase(8, 360)]
        public void LayoutMatchesItsSpace(int count, float spread)
        {
            m_Sensor.RayCount = count;
            m_Sensor.Spread = spread;
            m_Sensor.InitSensor();
            Assert.That(
                Observe().Values.Count,
                Is.EqualTo(((BoxSpace)m_Sensor.GetObservationSpace()).Dimensions.Count)
            );
            Assert.That(
                Observe().Values.TrueForAll(v => float.IsFinite(v) && v >= 0 && v <= 1),
                Is.True
            );
        }

        [Test]
        public void PrefabAssetCannotSynthesizeEmptyRayObservations()
        {
            var path = AssetDatabase.GenerateUniqueAssetPath("Assets/ScholaInvalidRaycast.prefab");
            try
            {
                var prefab = PrefabUtility.SaveAsPrefabAsset(m_Root, path);
                var sensor = prefab.GetComponent<RaycastSensor>();
                StringAssert.Contains(
                    "loaded scene",
                    Assert.Throws<InvalidOperationException>(() => sensor.InitSensor()).Message
                );
                StringAssert.Contains(
                    "loaded scene",
                    Assert
                        .Throws<InvalidOperationException>(() => sensor.CollectObservations())
                        .Message
                );
            }
            finally
            {
                AssetDatabase.DeleteAsset(path);
            }
        }

        [Test]
        public void ChangingLayoutRequiresReinitialization()
        {
            m_Sensor.RayCount = 4;
            Assert.Throws<InvalidOperationException>(() => Observe());
            m_Sensor.InitSensor();
            Assert.That(Observe().Values.Count, Is.EqualTo(8));
        }
    }
}
