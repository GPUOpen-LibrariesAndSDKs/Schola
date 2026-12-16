// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;

namespace AMD.Schola.Tests.Actuators
{
    public sealed class PhysicsActuatorTests
    {
        GameObject m_Object;
        Rigidbody m_Body;
        SimulationMode m_Mode;

        [SetUp]
        public void Setup()
        {
            m_Mode = Physics.simulationMode;
            Physics.simulationMode = SimulationMode.Script;
            m_Object = new GameObject("physics actuator test");
            m_Body = m_Object.AddComponent<Rigidbody>();
            m_Body.useGravity = false;
        }

        [TearDown]
        public void Cleanup()
        {
            UnityEngine.Object.DestroyImmediate(m_Object);
            Physics.simulationMode = m_Mode;
        }

        static BoxPoint Box(params float[] values) =>
            new BoxPoint { Values = new System.Collections.Generic.List<float>(values) };

        [Test]
        public void MovementUsesHeldAccelerationAndLocalAxes()
        {
            var actuator = m_Object.AddComponent<MovementActuator>();
            actuator.Axes = ActuatorAxes.Z;
            actuator.Acceleration = 10;
            m_Body.rotation = Quaternion.Euler(0, 90, 0);
            actuator.InitActuator();
            actuator.TakeAction(Box(1));
            actuator.ApplyPhysics(0.02f);
            Physics.Simulate(0.02f);
            Assert.That(m_Body.linearVelocity.x, Is.EqualTo(0.2f).Within(0.01));
            actuator.ApplyPhysics(0.02f);
            Physics.Simulate(0.02f);
            Assert.That(m_Body.linearVelocity.x, Is.EqualTo(0.4f).Within(0.01));
            actuator.ClearPhysicsAction();
            var velocity = m_Body.linearVelocity;
            actuator.ApplyPhysics(0.02f);
            Physics.Simulate(0.02f);
            Assert.That((m_Body.linearVelocity - velocity).magnitude, Is.LessThan(0.01f));
        }

        [Test]
        public void InvalidMovementIsRejectedBeforeMutation()
        {
            var actuator = m_Object.AddComponent<MovementActuator>();
            actuator.InitActuator();
            Assert.Throws<ArgumentException>(() => actuator.ValidateAction(Box(float.NaN, 0)));
            Assert.Throws<ArgumentException>(() => actuator.TakeAction(Box(2, 0)));
            actuator.ApplyPhysics(0.02f);
            Physics.Simulate(0.02f);
            Assert.That(m_Body.position, Is.EqualTo(Vector3.zero));
        }

        [Test]
        public void RotationUsesTorqueAndCanTargetAimTransform()
        {
            var actuator = m_Object.AddComponent<RotationActuator>();
            actuator.InitActuator();
            actuator.TakeAction(Box(1));
            actuator.ApplyPhysics(0.02f);
            Physics.Simulate(0.02f);
            Assert.That(m_Body.angularVelocity.y, Is.GreaterThan(0));
            var aim = new GameObject("aim");
            aim.transform.SetParent(m_Object.transform, false);
            actuator.AimTarget = aim.transform;
            actuator.Scale = 10;
            actuator.InitActuator();
            actuator.TakeAction(Box(1));
            Assert.That(aim.transform.localEulerAngles.y, Is.EqualTo(10).Within(0.01));
        }

        [TestCase(-1f, -1f)]
        [TestCase(-0.33f, 0f)]
        [TestCase(0f, 0f)]
        [TestCase(0.33f, 0f)]
        [TestCase(1f, 1f)]
        public void CompatibleTeleportHasAnInclusiveDeadZone(float input, float expected)
        {
            var actuator = m_Object.AddComponent<TeleportActuator>();
            actuator.InputMode = TeleportInputMode.SB3Continuous;
            actuator.Axes = ActuatorAxes.X;
            actuator.InitActuator();
            m_Body.linearVelocity = Vector3.one;
            actuator.TakeAction(Box(input));
            Assert.That(m_Body.position.x, Is.EqualTo(expected).Within(0.001));
            Assert.That(m_Body.linearVelocity, Is.EqualTo(Vector3.zero));
            actuator.ApplyPhysics(0.02f);
            Assert.That(
                m_Body.position.x,
                Is.EqualTo(expected).Within(0.001),
                "Held input must not repeat a teleport."
            );
        }

        [Test]
        public void NativeTeleportPreservesCategoriesAndRejectsModeMismatch()
        {
            var actuator = m_Object.AddComponent<TeleportActuator>();
            actuator.InitActuator();
            var space = (MultiDiscreteSpace)actuator.GetActionSpace();
            Assert.That(space.High, Is.EqualTo(new[] { 3, 3 }));
            actuator.TakeAction(new MultiDiscretePoint { Values = { 1, 2 } });
            Assert.That(m_Body.position, Is.EqualTo(new Vector3(1, 0, -1)));
            Assert.Throws<ArgumentException>(() => actuator.TakeAction(Box(0, 0)));
            Assert.Throws<ArgumentException>(() =>
                actuator.TakeAction(new MultiDiscretePoint { Values = { 3, 0 } })
            );
            Assert.That(m_Body.position, Is.EqualTo(new Vector3(1, 0, -1)));
        }

        [TestCase(true)]
        [TestCase(false)]
        public void RelativeMovementAndTeleportFollowBodyRatherThanParent(bool bodyRelative)
        {
            var parent = new GameObject("rotated parent");
            try
            {
                parent.transform.rotation = Quaternion.Euler(0, 90, 0);
                m_Object.transform.SetParent(parent.transform, false);
                m_Object.transform.rotation = Quaternion.identity;
                m_Body.rotation = Quaternion.identity;
                Physics.SyncTransforms();
                var movement = m_Object.AddComponent<MovementActuator>();
                movement.LocalSpace = bodyRelative;
                movement.Axes = ActuatorAxes.Z;
                movement.InitActuator();
                movement.TakeAction(Box(1));
                movement.ApplyPhysics(.02f);
                Physics.Simulate(.02f);
                Assert.That(m_Body.linearVelocity.z, Is.GreaterThan(0));
                Assert.That(m_Body.linearVelocity.x, Is.EqualTo(0).Within(.0001));
                var teleport = m_Object.AddComponent<TeleportActuator>();
                teleport.LocalSpace = bodyRelative;
                teleport.Axes = ActuatorAxes.Z;
                teleport.InitActuator();
                var before = m_Body.position;
                teleport.TakeAction(new MultiDiscretePoint { Values = { 1 } });
                Assert.That(
                    ((m_Body.position - before) - Vector3.forward).magnitude,
                    Is.LessThan(.0001f)
                );
            }
            finally
            {
                m_Object.transform.SetParent(null, true);
                UnityEngine.Object.DestroyImmediate(parent);
            }
        }

        [TestCase(true)]
        [TestCase(false)]
        public void TorqueAxesFollowBodyRatherThanParent(bool bodyRelative)
        {
            var parent = new GameObject("torque parent");
            try
            {
                parent.transform.rotation = Quaternion.Euler(0, 90, 0);
                m_Object.transform.SetParent(parent.transform, false);
                m_Object.transform.rotation = Quaternion.identity;
                m_Body.rotation = Quaternion.identity;
                Physics.SyncTransforms();
                var rotation = m_Object.AddComponent<RotationActuator>();
                rotation.LocalSpace = bodyRelative;
                rotation.Axes = ActuatorAxes.Z;
                rotation.InitActuator();
                rotation.TakeAction(Box(1));
                rotation.ApplyPhysics(.02f);
                Physics.Simulate(.02f);
                Assert.That(m_Body.angularVelocity.z, Is.GreaterThan(0));
                Assert.That(m_Body.angularVelocity.x, Is.EqualTo(0).Within(.0001));
            }
            finally
            {
                m_Object.transform.SetParent(null, true);
                UnityEngine.Object.DestroyImmediate(parent);
            }
        }

        [TestCase(typeof(MovementActuator), "m_BodyRelativeAxes", false)]
        [TestCase(typeof(RotationActuator), "m_TargetRelativeAxes", false)]
        [TestCase(typeof(TeleportActuator), "m_BodyRelativeOffset", true)]
        public void RenamedFrameSettingsPreserveSerializedLocalSpace(
            Type type,
            string field,
            bool value
        )
        {
            var actuator = m_Object.AddComponent(type);
            var path = AssetDatabase.GenerateUniqueAssetPath("Assets/ScholaLegacyActuator.prefab");
            try
            {
                var serialized = new SerializedObject(actuator);
                serialized.FindProperty(field).boolValue = value;
                serialized.ApplyModifiedPropertiesWithoutUndo();
                PrefabUtility.SaveAsPrefabAsset(m_Object, path);
                var yaml = System.IO.File.ReadAllText(path).Replace(field + ":", "m_LocalSpace:");
                System.IO.File.WriteAllText(path, yaml);
                AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
                var reloaded = AssetDatabase.LoadAssetAtPath<GameObject>(path).GetComponent(type);
                Assert.That(
                    (bool)type.GetProperty("LocalSpace").GetValue(reloaded),
                    Is.EqualTo(value)
                );
                Assert.That(
                    new SerializedObject(reloaded).FindProperty(field).boolValue,
                    Is.EqualTo(value)
                );
            }
            finally
            {
                AssetDatabase.DeleteAsset(path);
            }
        }

        [Test]
        public void MovementCollidesWithWall()
        {
            m_Object.AddComponent<BoxCollider>();
            var wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
            try
            {
                wall.transform.position = new Vector3(2, 0, 0);
                wall.transform.localScale = new Vector3(0.5f, 10, 10);
                var actuator = m_Object.AddComponent<MovementActuator>();
                actuator.Axes = ActuatorAxes.X;
                actuator.InitActuator();
                actuator.TakeAction(Box(1));
                Physics.SyncTransforms();
                for (var i = 0; i < 50; i++)
                {
                    actuator.ApplyPhysics(0.02f);
                    Physics.Simulate(0.02f);
                }
                Assert.That(m_Body.position.x, Is.LessThan(1.4f));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(wall);
            }
        }
    }
}
