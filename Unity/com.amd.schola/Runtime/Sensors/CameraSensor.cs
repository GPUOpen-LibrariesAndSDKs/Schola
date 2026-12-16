// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace AMD.Schola
{
    /// <summary>Synchronous normalized CHW images, with the top row first.</summary>
    [AddComponentMenu("Schola/Sensors/Camera Sensor")]
    public sealed class CameraSensor : MonoBehaviour, ISensor
    {
        [SerializeField]
        string m_ObservationKey = "camera";

        [SerializeField]
        Camera m_Camera;

        [SerializeField, Range(36, 1024)]
        int m_Width = 84;

        [SerializeField, Range(36, 1024)]
        int m_Height = 84;

        [SerializeField]
        bool m_Grayscale;
        RenderTexture m_Target;
        Texture2D m_Readback;
        string m_Layout;
        public string ObservationKey
        {
            get => m_ObservationKey;
            set => m_ObservationKey = value;
        }
        public Camera CaptureCamera
        {
            get => m_Camera;
            set => m_Camera = value;
        }
        public int Width
        {
            get => m_Width;
            set => m_Width = value;
        }
        public int Height
        {
            get => m_Height;
            set => m_Height = value;
        }
        public bool Grayscale
        {
            get => m_Grayscale;
            set => m_Grayscale = value;
        }
        int Channels => m_Grayscale ? 1 : 3;
        string Layout => $"{m_ObservationKey}:{m_Width}:{m_Height}:{Channels}";

        void Validate()
        {
            if (
                string.IsNullOrWhiteSpace(m_ObservationKey)
                || m_Width < 36
                || m_Width > 1024
                || m_Height < 36
                || m_Height > 1024
            )
                throw new ArgumentException(
                    "Camera Sensor requires a key and image dimensions between 36 and 1024."
                );
            if (m_Layout != null && m_Layout != Layout)
                throw new InvalidOperationException(
                    "Camera layout changed. Reinitialize for a new session/model."
                );
        }

        public void InitSensor()
        {
            Release();
            m_Layout = null;
            Validate();
            if (m_Camera == null)
                m_Camera = GetComponent<Camera>();
            if (m_Camera == null)
                throw new InvalidOperationException("Assign a Camera to Camera Sensor.");
            if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
                throw new NotSupportedException(
                    "Camera Sensor requires graphics. Remove -nographics and use a graphics-enabled Unity Editor/player, or remove the camera sensor for non-visual headless training."
                );
            var pipeline = GraphicsSettings.currentRenderPipeline;
            if (
                pipeline != null
                && pipeline.GetType().Namespace != "UnityEngine.Rendering.Universal"
            )
                throw new NotSupportedException(
                    "Camera Sensor supports Built-in and URP rendering. This render pipeline has not been validated."
                );
            m_Target = new RenderTexture(
                m_Width,
                m_Height,
                24,
                RenderTextureFormat.ARGB32,
                RenderTextureReadWrite.Linear
            )
            {
                name = "Schola Camera Observation",
                hideFlags = HideFlags.HideAndDontSave,
            };
            try
            {
                if (!m_Target.Create())
                    throw new InvalidOperationException(
                        "Could not allocate the camera observation render target."
                    );
                m_Readback = new Texture2D(m_Width, m_Height, TextureFormat.RGB24, false, true)
                {
                    hideFlags = HideFlags.HideAndDontSave,
                };
                m_Layout = Layout;
            }
            catch
            {
                Release();
                throw;
            }
        }

        public Space GetObservationSpace()
        {
            Validate();
            var space = new BoxSpace { Shape = { Channels, m_Height, m_Width } };
            for (var i = 0; i < Channels * m_Height * m_Width; i++)
                space.Dimensions.Add(new BoxSpaceDimension(0, 1));
            return space;
        }

        public Point CollectObservations()
        {
            Validate();
            if (m_Target == null || m_Readback == null)
                InitSensor();
            var previousTarget = m_Camera.targetTexture;
            var previousActive = RenderTexture.active;
            var previousAspect = m_Camera.aspect;
            try
            {
                m_Camera.aspect = (float)m_Width / m_Height;
                if (GraphicsSettings.currentRenderPipeline == null)
                {
                    m_Camera.targetTexture = m_Target;
                    m_Camera.Render();
                }
                else
                {
                    var request = new RenderPipeline.StandardRequest { destination = m_Target };
                    if (!RenderPipeline.SupportsRenderRequest(m_Camera, request))
                        throw new NotSupportedException(
                            "Camera Sensor requires a URP Base Camera supporting StandardRequest. Check the camera renderer/stack."
                        );
                    RenderPipeline.SubmitRenderRequest(m_Camera, request);
                }
                RenderTexture.active = m_Target;
                m_Readback.ReadPixels(new Rect(0, 0, m_Width, m_Height), 0, 0, false);
                m_Readback.Apply(false, false);
                var pixels = m_Readback.GetPixels32();
                var result = new BoxPoint { Shape = { Channels, m_Height, m_Width } };
                for (var channel = 0; channel < Channels; channel++)
                for (var y = 0; y < m_Height; y++)
                for (var x = 0; x < m_Width; x++)
                {
                    var pixel = pixels[(m_Height - 1 - y) * m_Width + x];
                    result.Values.Add(
                        m_Grayscale
                            ? (0.2126f * pixel.r + 0.7152f * pixel.g + 0.0722f * pixel.b) / 255f
                            : (
                                channel == 0 ? pixel.r
                                : channel == 1 ? pixel.g
                                : pixel.b
                            ) / 255f
                    );
                }
                return result;
            }
            finally
            {
                m_Camera.targetTexture = previousTarget;
                m_Camera.aspect = previousAspect;
                RenderTexture.active = previousActive;
            }
        }

        void Release()
        {
            if (m_Target != null)
            {
                m_Target.Release();
                DestroyOwned(m_Target);
                m_Target = null;
            }
            if (m_Readback != null)
            {
                DestroyOwned(m_Readback);
                m_Readback = null;
            }
        }

        static void DestroyOwned(UnityEngine.Object item)
        {
            if (Application.isPlaying)
                Destroy(item);
            else
                DestroyImmediate(item);
        }

        void OnDisable() => Release();

        void OnDestroy() => Release();
    }
}
