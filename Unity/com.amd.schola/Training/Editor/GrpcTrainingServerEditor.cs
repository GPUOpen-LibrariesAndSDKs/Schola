// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using UnityEditor;

namespace AMD.Schola.Training.Editor
{
    /// <summary>
    /// Inspector for <see cref="GrpcTrainingServer"/>. Greys out the script settings until Run
    /// Script On Play is ticked and only shows the fields for the chosen script and Python
    /// environment, the way Unreal's EditCondition and EditConditionHides do on the gRPC Gym
    /// Connector.
    /// </summary>
    [CustomEditor(typeof(GrpcTrainingServer))]
    public sealed class GrpcTrainingServerEditor : UnityEditor.Editor
    {
        public override void OnInspectorGUI()
        {
            serializedObject.Update();

            var environmentsProp = serializedObject.FindProperty("m_Environments");
            var environmentProp = serializedObject.FindProperty("m_Environment");

            using (new EditorGUI.DisabledScope(((GrpcTrainingServer)target).IsRunning))
            {
                EditorGUILayout.PropertyField(environmentsProp);
                using (new EditorGUI.DisabledScope(environmentsProp.arraySize > 0))
                    EditorGUILayout.PropertyField(environmentProp);
                EditorGUILayout.PropertyField(serializedObject.FindProperty("m_DedicatedPhysics"));
                if (serializedObject.FindProperty("m_DedicatedPhysics").boolValue)
                {
                    EditorGUILayout.PropertyField(
                        serializedObject.FindProperty("m_PhysicsDeltaTime")
                    );
                    EditorGUILayout.PropertyField(
                        serializedObject.FindProperty("m_PhysicsSubsteps")
                    );
                    EditorGUILayout.HelpBox(
                        "Dedicated training controls all 3D physics. Stop other physics drivers and use phased environments.",
                        MessageType.Info
                    );
                }
            }

            if (environmentsProp.arraySize > 0 && environmentProp.objectReferenceValue != null)
            {
                EditorGUILayout.HelpBox(
                    "Environments is populated, so the single Environment field is ignored.",
                    MessageType.Warning
                );
            }

            EditorGUILayout.HelpBox(
                "Environment ids follow the Environments list order. With an empty list, Environment or the local component serves as environment 0.",
                MessageType.Info
            );
            EditorGUILayout.PropertyField(serializedObject.FindProperty("m_Port"));
            EditorGUILayout.PropertyField(serializedObject.FindProperty("m_RequestTimeoutSeconds"));
            EditorGUILayout.PropertyField(serializedObject.FindProperty("m_MaxRequestsPerFrame"));
            if (!UnityEngine.Application.runInBackground)
            {
                EditorGUILayout.HelpBox(
                    "Run In Background is off. Enable it in Edit → Project Settings → Player so training continues when Unity loses focus; otherwise the trainer can hang and fail with DEADLINE_EXCEEDED.",
                    MessageType.Warning
                );
            }
            EditorGUILayout.HelpBox(
                "Editor-hosted GymService (default port 8000). Override with -ScholaPort=. "
                    + "Train with: schola unity train --port <port>. "
                    + "The bundled universal macOS plugin supports Intel and native Apple Silicon Editors.",
                MessageType.Info
            );

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Script Settings", EditorStyles.boldLabel);

            var runScript = serializedObject.FindProperty("m_RunScriptOnPlay");
            EditorGUILayout.PropertyField(runScript);

            using (new EditorGUI.DisabledScope(!runScript.boolValue))
            using (new EditorGUI.IndentLevelScope())
            {
                TrainingScriptSettingsDrawer.Draw(
                    serializedObject.FindProperty("m_ScriptSettings")
                );
            }

            serializedObject.ApplyModifiedProperties();
        }
    }
}
