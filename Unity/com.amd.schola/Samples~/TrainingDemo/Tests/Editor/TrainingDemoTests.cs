// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
using System.IO;
using System.Linq;
using AMD.Schola;
using AMD.Schola.Samples.TrainingDemo.Editor;
using AMD.Schola.Training;
using NUnit.Framework;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace AMD.Schola.Samples.TrainingDemo.Tests
{
    public sealed class TrainingDemoTests
    {
        [UnityEngine.TestTools.UnityTearDown]
        public System.Collections.IEnumerator Cleanup()
        {
            if (Application.isPlaying)
                yield return new UnityEngine.TestTools.ExitPlayMode();
            foreach (var runner in Object.FindObjectsByType<PolicyRunner>(FindObjectsSortMode.None))
                runner.StopRunning();
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        }

        [TestCase("ScholaTrainingDemo", 10000, "ckpt/unity_ppo")]
        [TestCase("ScholaDangerZoneTraining", 100000, "ckpt/danger_zone")]
        public void ShippedTrainingScene_HasTrainingScriptDefaults(
            string sceneName,
            int timesteps,
            string checkpointPath
        )
        {
            var path = $"{DangerZoneSceneBuilder.SamplePath()}/Scenes/{sceneName}.unity";
            EditorSceneManager.OpenScene(path);
            var server = Object.FindFirstObjectByType<GrpcTrainingServer>();
            Assert.That(server, Is.Not.Null);

            using var serializedServer = new SerializedObject(server);
            var settings = server.ScriptSettings.BuiltinSettings;
            Assert.That(serializedServer.FindProperty("m_Port").intValue, Is.EqualTo(8000));
            Assert.That(settings.Timesteps, Is.EqualTo(timesteps));
            Assert.That(settings.CheckpointPath, Is.EqualTo(checkpointPath));
            Assert.That(settings.ExportFinalModelToOnnx, Is.True);

            // Unity can supply defaults on load even when the scene omits the fields.
            var sceneLines = File.ReadAllLines(path);
            foreach (
                var field in new[]
                {
                    "  m_ScriptSettings:",
                    "  m_RunScriptOnPlay: 0",
                    "  m_Environments: []",
                }
            )
                Assert.That(
                    sceneLines.Contains(field),
                    Is.True,
                    $"Missing '{field.Trim()}' in {sceneName}."
                );
        }

        [UnityEngine.TestTools.UnityTest]
        public System.Collections.IEnumerator ShippedInferenceScene_RunsWithoutPythonAndReachesTarget()
        {
            var script = AssetDatabase.FindAssets("TrainingDemoSceneBuilder t:MonoScript")[0];
            var sample = Path.GetDirectoryName(
                Path.GetDirectoryName(AssetDatabase.GUIDToAssetPath(script))
            );
            EditorSceneManager.OpenScene(sample + "/Scenes/ScholaInferenceDemo.unity");
            yield return new UnityEngine.TestTools.EnterPlayMode();
            var agent = Object.FindFirstObjectByType<ScholaAgent>();
            var target = GameObject.Find("Target").transform;
            for (
                var frame = 0;
                frame < 256 && Vector3.Distance(agent.transform.position, target.position) > 0.2f;
                frame++
            )
                yield return null;
            yield return null;
            Assert.That(
                Vector3.Distance(agent.transform.position, target.position),
                Is.LessThanOrEqualTo(0.2f)
            );
            Assert.That(Object.FindFirstObjectByType<GrpcTrainingServer>(), Is.Null);
            Assert.That(Object.FindFirstObjectByType<PolicyRunner>().IsRunning, Is.False);
            yield return new UnityEngine.TestTools.ExitPlayMode();
        }

        [TestCase(false)]
        [TestCase(true)]
        public void GeneratedScene_SavesReloadsAndHasOneActionDriver(bool inference)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            TrainingDemoSceneBuilder.Populate(inference);
            const string path = "Assets/US6-test-scene.unity";
            try
            {
                Assert.That(
                    EditorSceneManager.SaveScene(
                        UnityEngine.SceneManagement.SceneManager.GetActiveScene(),
                        path
                    ),
                    Is.True
                );
                EditorSceneManager.OpenScene(path);
                var agent = Object.FindFirstObjectByType<ScholaAgent>();
                Assert.That(agent.Sensors.Count, Is.EqualTo(2));
                Assert.That(agent.Actuators.Count, Is.EqualTo(1));
                Assert.That(
                    ((TranslateActuator)agent.Actuators[0]).MaxDisplacement,
                    Is.EqualTo(0.1f)
                );
                Assert.That(
                    Object.FindFirstObjectByType<GrpcTrainingServer>() != null,
                    Is.EqualTo(!inference)
                );
                var runner = Object.FindFirstObjectByType<PolicyRunner>();
                Assert.That(runner != null, Is.EqualTo(inference));
                if (inference)
                {
                    Assert.That(runner.Model, Is.Not.Null);
                    Assert.That(runner.StartRunning(), Is.True);
                    runner.StopRunning();
                }
                else
                {
                    var environmentComponent =
                        Object.FindFirstObjectByType<SingleAgentEnvironment>();
                    var environment = environmentComponent.AsTrainingEnvironment();
                    environment.Initialize();
                    environment.Reset();
                    // Reach the goal via real environment steps, then verify snapshot reset.
                    var initial = agent.transform.position;
                    var action = new DictPoint();
                    var delta = new BoxPoint();
                    delta.Values.AddRange(new[] { 0.1f, 0f, 0f });
                    action.Points["translate"] = delta;
                    for (var i = 0; i < 20; i++)
                        environment.Step(
                            new System.Collections.Generic.Dictionary<string, Point>
                            {
                                [SingleAgentAdapter.DefaultAgentId] = action,
                            }
                        );
                    Assert.That(agent.transform.position.x, Is.GreaterThan(initial.x + 1.7f));
                    environment.Reset();
                    Assert.That(agent.transform.position, Is.EqualTo(initial));
                }
            }
            finally
            {
                foreach (
                    var runner in Object.FindObjectsByType<PolicyRunner>(FindObjectsSortMode.None)
                )
                    runner.StopRunning();
                EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
                AssetDatabase.DeleteAsset(path);
            }
        }
    }
}
