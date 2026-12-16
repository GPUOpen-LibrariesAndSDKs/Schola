// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using UnityEditor;

namespace AMD.Schola.Training.Editor
{
    /// <summary>
    /// Shared Inspector drawing for <see cref="TrainingScriptSettings"/> on the gRPC training server.
    /// </summary>
    static class TrainingScriptSettingsDrawer
    {
        public static void Draw(SerializedProperty settings)
        {
            var scriptType = settings.FindPropertyRelative("ScriptType");
            EditorGUILayout.PropertyField(scriptType);

            if (scriptType.enumValueIndex == (int)ScriptType.Other)
            {
                EditorGUILayout.LabelField("Custom Script", EditorStyles.miniBoldLabel);
                DrawCustomSettings(settings.FindPropertyRelative("CustomScriptSettings"));
                return;
            }

            EditorGUILayout.LabelField("Python Env Settings", EditorStyles.miniBoldLabel);
            var envType = settings.FindPropertyRelative("EnvType");
            EditorGUILayout.PropertyField(envType);

            if (envType.enumValueIndex == (int)PythonEnvironmentType.Conda)
            {
                EditorGUILayout.PropertyField(settings.FindPropertyRelative("CondaEnvName"));
            }
            else if (envType.enumValueIndex == (int)PythonEnvironmentType.CustomPythonPath)
            {
                EditorGUILayout.PropertyField(settings.FindPropertyRelative("CustomPythonPath"));
            }

            EditorGUILayout.LabelField("Python Script", EditorStyles.miniBoldLabel);
            var pythonScriptType = settings.FindPropertyRelative("PythonScriptType");
            EditorGUILayout.PropertyField(pythonScriptType);

            if (pythonScriptType.enumValueIndex == (int)PythonScriptType.Custom)
            {
                DrawCustomSettings(settings.FindPropertyRelative("CustomPythonScriptSettings"));
            }
            else
            {
                DrawBuiltinSettings(settings.FindPropertyRelative("BuiltinSettings"));
            }
        }

        static void DrawBuiltinSettings(SerializedProperty builtin)
        {
            EditorGUILayout.PropertyField(builtin.FindPropertyRelative("Timesteps"));
            EditorGUILayout.PropertyField(builtin.FindPropertyRelative("Seed"));
            EditorGUILayout.PropertyField(builtin.FindPropertyRelative("CheckpointPath"));

            var export = builtin.FindPropertyRelative("ExportFinalModelToOnnx");
            EditorGUILayout.PropertyField(export);
            using (new EditorGUI.DisabledScope(!export.boolValue))
            {
                EditorGUILayout.PropertyField(builtin.FindPropertyRelative("OnnxPath"));
            }
        }

        static void DrawCustomSettings(SerializedProperty custom)
        {
            EditorGUILayout.PropertyField(custom.FindPropertyRelative("LaunchScript"));
            EditorGUILayout.PropertyField(custom.FindPropertyRelative("Args"), true);
            EditorGUILayout.PropertyField(custom.FindPropertyRelative("Flags"), true);
        }
    }
}
