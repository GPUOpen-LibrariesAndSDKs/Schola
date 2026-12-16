// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using AMD.Schola.Training;
using UnityEditor;
using UnityEngine;

namespace AMD.Schola.Tests.Training
{
    /// <summary>
    /// Batch-mode host for Test/unity/test_unity_live.py. Uses real US1/2/3 runtime
    /// components and Editor updates to pump the same transport used in Play Mode.
    /// Set <c>SCHOLA_TEST_UNITY_AGENTS=2</c> for two agents per environment and
    /// <c>SCHOLA_TEST_UNITY_ENVS=2</c> for two environments on the same gRPC connection.
    /// </summary>
    public static class TrainingIntegrationHost
    {
        static GrpcTrainingServer s_Server;

        [InitializeOnLoadMethod]
        static void RestoreAfterReload()
        {
            // Unity can reload once more after executing a batch entry point when
            // test-assembly defines change. Restore only this explicitly requested host.
            if (
                Application.isBatchMode
                && Array.IndexOf(
                    System.Environment.GetCommandLineArgs(),
                    "AMD.Schola.Tests.Training.TrainingIntegrationHost.Run"
                ) >= 0
            )
                EditorApplication.delayCall += Run;
        }

        sealed class Episode : MonoBehaviour, IReward, IEpisodeStatus
        {
            public Transform Agent;
            public Episode[] Team = Array.Empty<Episode>();
            int m_Steps;

            public bool HasArrived => Agent.position.x >= 0.2f;

            public void OnEpisodeReset() => m_Steps = 0;

            public float ComputeReward()
            {
                m_Steps++;
                return Agent.position.x;
            }

            public void GetStatus(out bool terminated, out bool truncated)
            {
                // Shared team completion so SB3's shared-policy path sees every agent finish
                // on the same step.
                terminated = true;
                foreach (var member in Team)
                {
                    if (member == null || !member.HasArrived)
                        terminated = false;
                }
                if (Team.Length == 0)
                    terminated = HasArrived;
                truncated = !terminated && m_Steps >= 4;
            }
        }

        static double s_ReadyAfter;

        public static void Run()
        {
            s_ReadyAfter = EditorApplication.timeSinceStartup + 2;
            EditorApplication.update -= StartWhenReady;
            EditorApplication.update += StartWhenReady;
        }

        static void StartWhenReady()
        {
            // Initial package import can compile again after executeMethod. Never start
            // native gRPC threads until imports and domain reloads have settled.
            if (EditorApplication.isCompiling || EditorApplication.isUpdating)
            {
                s_ReadyAfter = EditorApplication.timeSinceStartup + 2;
                return;
            }
            if (EditorApplication.timeSinceStartup < s_ReadyAfter)
                return;
            EditorApplication.update -= StartWhenReady;
            if (s_Server != null && s_Server.IsRunning)
                return;
            var previous = GameObject.Find("US4 integration environment");
            if (previous != null)
                UnityEngine.Object.DestroyImmediate(previous);
            var root = new GameObject("US4 integration environment");
            var agentCount = AgentCount();
            var port = int.Parse(
                System.Environment.GetEnvironmentVariable("SCHOLA_TEST_UNITY_PORT") ?? "8000"
            );
            var server = root.AddComponent<GrpcTrainingServer>();
            server.DedicatedPhysics = Parity;

            var count = Math.Max(
                1,
                int.Parse(
                    System.Environment.GetEnvironmentVariable("SCHOLA_TEST_UNITY_ENVS") ?? "1"
                )
            );
            var environments = new IScholaEnvironment[count];
            for (var i = 0; i < count; i++)
            {
                var environmentRoot = new GameObject($"Environment {i}");
                environmentRoot.transform.SetParent(root.transform);
                environmentRoot.transform.localPosition = Parity
                    ? new Vector3(i * 30, 0, 0)
                    : new Vector3(0, 0, i * agentCount);
                if (Parity)
                    CreateArena(environmentRoot);
                environments[i] =
                    agentCount > 1
                        ? CreateMultiAgent(environmentRoot, agentCount)
                        : CreateSingleAgent(environmentRoot).AsTrainingEnvironment();
            }
            server.StartServer(environments, port);
            s_Server = server;
            EditorApplication.update += server.PumpRequests;
            // The test process owns and terminates this dedicated batch Editor.
            Debug.Log($"SCHOLA_US4_READY:{server.BoundPort}");
        }

        static int AgentCount()
        {
            var raw = System.Environment.GetEnvironmentVariable("SCHOLA_TEST_UNITY_AGENTS");
            if (string.IsNullOrEmpty(raw))
                return 1;
            return Math.Max(1, int.Parse(raw));
        }

        static SingleAgentEnvironment CreateSingleAgent(GameObject root)
        {
            var agentObject = new GameObject("Agent");
            agentObject.transform.SetParent(root.transform);
            agentObject.transform.localPosition = Vector3.zero;
            var agent = BindTranslateAgent(agentObject);
            var episode = root.AddComponent<Episode>();
            episode.Agent = agentObject.transform;
            episode.Team = new[] { episode };
            // A lone agent's hooks may sit on the environment's GameObject.
            var environment = root.AddComponent<SingleAgentEnvironment>();
            environment.SetAgent(agent);
            return environment;
        }

        static MultiAgentEnvironment CreateMultiAgent(GameObject root, int agentCount)
        {
            var agents = new List<KeyValuePair<string, ScholaAgent>>();
            var team = new Episode[agentCount];
            for (var i = 0; i < agentCount; i++)
            {
                var agentObject = new GameObject($"Agent {i}");
                agentObject.transform.SetParent(root.transform);
                agentObject.transform.localPosition = new Vector3(0, 0, i);
                var agent = BindTranslateAgent(agentObject);
                var episode = agentObject.AddComponent<Episode>();
                episode.Agent = agentObject.transform;
                team[i] = episode;
                agents.Add(new KeyValuePair<string, ScholaAgent>($"agent_{i}", agent));
            }
            foreach (var episode in team)
                episode.Team = team;
            var environment = root.AddComponent<MultiAgentEnvironment>();
            environment.SetAgents(agents);
            return environment;
        }

        static bool Parity =>
            System.Environment.GetEnvironmentVariable("SCHOLA_TEST_UNITY_PARITY") == "1";

        static void CreateArena(GameObject root)
        {
            var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
            floor.transform.SetParent(root.transform, false);
            floor.transform.localPosition = new Vector3(0, -1, 0);
            floor.transform.localScale = new Vector3(20, 1, 20);
            var wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
            wall.transform.SetParent(root.transform, false);
            wall.transform.localPosition = new Vector3(0, 1, 4);
            wall.transform.localScale = new Vector3(8, 3, 1);
            var material = new Material(Shader.Find("Unlit/Color"));
            material.color = Color.red;
            wall.GetComponent<Renderer>().sharedMaterial = material;
        }

        static ScholaAgent BindParityAgent(GameObject agentObject)
        {
            var body = agentObject.AddComponent<Rigidbody>();
            body.useGravity = false;
            body.constraints =
                RigidbodyConstraints.FreezeRotationX
                | RigidbodyConstraints.FreezeRotationZ
                | RigidbodyConstraints.FreezePositionY;
            agentObject.AddComponent<CapsuleCollider>();
            var position = agentObject.AddComponent<PositionSensor>();
            position.ObservationKey = "position";
            var rays = agentObject.AddComponent<RaycastSensor>();
            var cameraObject = new GameObject("Observation Camera");
            cameraObject.transform.SetParent(agentObject.transform, false);
            cameraObject.transform.localPosition = new Vector3(0, .5f, 0);
            var camera = cameraObject.AddComponent<Camera>();
            camera.enabled = false;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = Color.blue;
            var image = cameraObject.AddComponent<CameraSensor>();
            image.CaptureCamera = camera;
            image.Width = image.Height = 36;
            var movement = agentObject.AddComponent<MovementActuator>();
            movement.Body = body;
            var rotation = agentObject.AddComponent<RotationActuator>();
            rotation.Body = body;
            var teleport = agentObject.AddComponent<TeleportActuator>();
            teleport.Body = body;
            teleport.StepDistance = new Vector3(.1f, .1f, .1f);
            teleport.InputMode =
                System.Environment.GetEnvironmentVariable("SCHOLA_TEST_UNITY_DISCRETE") == "1"
                    ? TeleportInputMode.NativeDiscrete
                    : TeleportInputMode.SB3Continuous;
            var agent = agentObject.AddComponent<ScholaAgent>();
            agent.SetSensors(new ISensor[] { position, rays, image });
            agent.SetActuators(new IActuator[] { movement, rotation, teleport });
            return agent;
        }

        static ScholaAgent BindTranslateAgent(GameObject agentObject)
        {
            if (Parity)
                return BindParityAgent(agentObject);
            var sensor = agentObject.AddComponent<PositionSensor>();
            sensor.ObservationKey = "position";
            var actuator = agentObject.AddComponent<TranslateActuator>();
            actuator.MaxDisplacement = 0.1f;
            var agent = agentObject.AddComponent<ScholaAgent>();
            agent.SetSensors(new[] { sensor });
            agent.SetActuators(new[] { actuator });
            return agent;
        }
    }
}
