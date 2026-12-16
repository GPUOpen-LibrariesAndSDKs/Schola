// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections;
using System.Linq;
using System.Reflection;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Sensors
{
    public sealed class CameraSensorObservationTests
    {
        [Test]
        public void CameraSpacePreservesNormalizedChannelFirstShape()
        {
            var root = new GameObject("camera space");
            try
            {
                var sensor = root.AddComponent<CameraSensor>();
                sensor.Width = 36;
                sensor.Height = 40;
                var space = (BoxSpace)sensor.GetObservationSpace();
                Assert.That(space.Shape, Is.EqualTo(new[] { 3, 40, 36 }));
                Assert.That(space.Dimensions.Count, Is.EqualTo(3 * 40 * 36));
                Assert.That(space.Dimensions.All(d => d.Low == 0 && d.High == 1), Is.True);
                sensor.Grayscale = true;
                Assert.That(
                    ((BoxSpace)sensor.GetObservationSpace()).Shape,
                    Is.EqualTo(new[] { 1, 40, 36 })
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(root);
            }
        }

        [Test]
        public void GraphicslessInitializationExplainsHowToFixIt()
        {
            if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null)
                return;
            var root = new GameObject("graphicsless camera");
            try
            {
                root.AddComponent<Camera>();
                var sensor = root.AddComponent<CameraSensor>();
                Assert.That(
                    Assert.Throws<NotSupportedException>(() => sensor.InitSensor()).Message,
                    Does.Contain("Remove -nographics")
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(root);
            }
        }

        [UnityTest, Category("Graphics")]
        public IEnumerator BuiltInFramesAreFreshAndTopRowFirst() => Capture(false);

        [UnityTest, Category("Graphics")]
        public IEnumerator UrpFramesAreFreshAndTopRowFirst() => Capture(true);

        static IEnumerator Capture(bool urp)
        {
            var required = System
                .Environment.GetCommandLineArgs()
                .Any(a => a == "-ScholaRequireGraphics");
            if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
            {
                if (required)
                    Assert.Fail("Graphics CI must provide an actual rendering device.");
                Assert.Ignore("Run the graphics job to validate camera rendering.");
            }
            var pipelineType = AppDomain
                .CurrentDomain.GetAssemblies()
                .Select(a =>
                    a.GetType("UnityEngine.Rendering.Universal.UniversalRenderPipelineAsset")
                )
                .FirstOrDefault(t => t != null);
            if (urp && pipelineType == null)
            {
                if (required)
                    Assert.Fail("Graphics CI must install URP 17.3.");
                Assert.Ignore("The graphics validation project installs URP.");
            }
            var oldDefault = GraphicsSettings.defaultRenderPipeline;
            var oldQuality = QualitySettings.renderPipeline;
            var oldActive = RenderTexture.active;
            RenderPipelineAsset pipeline = null;
            var root = new GameObject("camera capture test");
            root.transform.position = new Vector3(2300, 900, -2500);
            Material red = null,
                blue = null;
            RenderTexture previousTarget = null;
            try
            {
                if (urp)
                    pipeline = (RenderPipelineAsset)
                        pipelineType
                            .GetMethod("Create", BindingFlags.Public | BindingFlags.Static)
                            .Invoke(null, new object[] { null });
                GraphicsSettings.defaultRenderPipeline = pipeline;
                QualitySettings.renderPipeline = null;
                yield return null;
                yield return null;
                var camera = root.AddComponent<Camera>();
                camera.enabled = false;
                camera.orthographic = true;
                camera.orthographicSize = 1;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = Color.black;
                camera.nearClipPlane = 0.1f;
                camera.farClipPlane = 10;
                camera.cullingMask = 1 << 30;
                var shader = Shader.Find(urp ? "Universal Render Pipeline/Unlit" : "Unlit/Color");
                Assert.That(shader, Is.Not.Null);
                red = new Material(shader);
                blue = new Material(shader);
                red.SetColor(urp ? "_BaseColor" : "_Color", Color.red);
                blue.SetColor(urp ? "_BaseColor" : "_Color", Color.blue);
                foreach (var top in new[] { true, false })
                {
                    var quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
                    quad.layer = 30;
                    quad.transform.SetParent(root.transform, false);
                    quad.transform.localPosition = new Vector3(0, top ? 0.5f : -0.5f, 2);
                    quad.transform.localScale = new Vector3(2, 1, 1);
                    quad.GetComponent<Renderer>().sharedMaterial = top ? red : blue;
                }
                var sensor = root.AddComponent<CameraSensor>();
                sensor.CaptureCamera = camera;
                sensor.Width = 36;
                sensor.Height = 36;
                previousTarget = new RenderTexture(40, 40, 0);
                previousTarget.Create();
                camera.targetTexture = previousTarget;
                camera.aspect = 1.23f;
                sensor.InitSensor();
                var frame = (BoxPoint)sensor.CollectObservations();
                Assert.That(frame.Shape, Is.EqualTo(new[] { 3, 36, 36 }));
                Assert.That(
                    frame.Values[9 * 36 + 18],
                    Is.GreaterThan(0.9),
                    "Top rows must contain the red quad."
                );
                Assert.That(
                    frame.Values[2 * 36 * 36 + 27 * 36 + 18],
                    Is.GreaterThan(0.9),
                    "Bottom rows must contain the blue quad."
                );
                red.SetColor(urp ? "_BaseColor" : "_Color", Color.green);
                var fresh = (BoxPoint)sensor.CollectObservations();
                Assert.That(fresh.Values[36 * 36 + 9 * 36 + 18], Is.GreaterThan(0.9));
                Assert.That(fresh.Values[9 * 36 + 18], Is.LessThan(0.1));
                Assert.That(camera.targetTexture, Is.SameAs(previousTarget));
                Assert.That(camera.aspect, Is.EqualTo(1.23f).Within(0.0001));
                Assert.That(RenderTexture.active, Is.SameAs(oldActive));
                sensor.enabled = false;
                sensor.enabled = true;
                sensor.InitSensor();
                Assert.That(
                    ((BoxPoint)sensor.CollectObservations()).Values.Count,
                    Is.EqualTo(frame.Values.Count)
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(root);
                GraphicsSettings.defaultRenderPipeline = oldDefault;
                QualitySettings.renderPipeline = oldQuality;
                RenderTexture.active = oldActive;
                if (red != null)
                    UnityEngine.Object.DestroyImmediate(red);
                if (blue != null)
                    UnityEngine.Object.DestroyImmediate(blue);
                if (previousTarget != null)
                {
                    previousTarget.Release();
                    UnityEngine.Object.DestroyImmediate(previousTarget);
                }
                if (pipeline != null)
                    UnityEngine.Object.DestroyImmediate(pipeline);
            }
        }
    }
}
