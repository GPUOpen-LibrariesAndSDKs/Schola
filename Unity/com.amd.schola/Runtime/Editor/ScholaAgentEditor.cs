// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

namespace AMD.Schola.Editor
{
    /// <summary>
    /// Custom Inspector for <see cref="ScholaAgent"/>. Automatically extracts matching
    /// <see cref="ISensor"/> / <see cref="IActuator"/> components when a GameObject is dropped
    /// onto the lists, displays inline configuration diagnostics, and offers auto-populate helpers.
    /// </summary>
    [CustomEditor(typeof(ScholaAgent))]
    public sealed class ScholaAgentEditor : UnityEditor.Editor
    {
        public override void OnInspectorGUI()
        {
            serializedObject.Update();

            var sensorsProp = serializedObject.FindProperty("m_Sensors");
            var actuatorsProp = serializedObject.FindProperty("m_Actuators");

            EditorGUILayout.PropertyField(sensorsProp, true);
            EditorGUILayout.PropertyField(actuatorsProp, true);

            NormalizeList<ISensor>(sensorsProp);
            NormalizeList<IActuator>(actuatorsProp);

            serializedObject.ApplyModifiedProperties();

            DrawDiagnostics(sensorsProp, actuatorsProp);

            EditorGUILayout.Space();
            using (new EditorGUILayout.HorizontalScope())
            {
                if (GUILayout.Button("Auto-Populate On Object"))
                {
                    AutoPopulate((ScholaAgent)target, includeChildren: false);
                }

                if (GUILayout.Button("Auto-Populate With Children"))
                {
                    AutoPopulate((ScholaAgent)target, includeChildren: true);
                }
            }
        }

        static void NormalizeList<T>(SerializedProperty listProp)
            where T : class
        {
            if (listProp == null || !listProp.isArray)
            {
                return;
            }

            for (var i = 0; i < listProp.arraySize; i++)
            {
                var element = listProp.GetArrayElementAtIndex(i);
                var component = element.objectReferenceValue as MonoBehaviour;
                if (component == null || component is T)
                {
                    continue;
                }

                // Dragging a GameObject into a MonoBehaviour slot picks its first MonoBehaviour.
                // Replace it with the matching ISensor/IActuator only when unambiguous, matching
                // ScholaAgent.OnValidate().
                MonoBehaviour uniqueMatch = null;
                var matchCount = 0;
                foreach (var candidate in component.GetComponents<MonoBehaviour>())
                {
                    if (candidate != null && candidate is T)
                    {
                        uniqueMatch = candidate;
                        matchCount++;
                        if (matchCount > 1)
                        {
                            break;
                        }
                    }
                }

                if (matchCount == 1)
                {
                    element.objectReferenceValue = uniqueMatch;
                }
            }
        }

        static void DrawDiagnostics(
            SerializedProperty sensorsProp,
            SerializedProperty actuatorsProp
        )
        {
            DrawListDiagnostics<ISensor>(
                sensorsProp,
                "Sensors",
                sensor => sensor.ObservationKey,
                "observation key"
            );
            DrawListDiagnostics<IActuator>(
                actuatorsProp,
                "Actuators",
                actuator => actuator.ActionKey,
                "action key"
            );
        }

        static void DrawListDiagnostics<T>(
            SerializedProperty listProp,
            string listLabel,
            Func<T, string> getKey,
            string keyLabel
        )
            where T : class
        {
            if (listProp == null || !listProp.isArray)
            {
                return;
            }

            var validCount = 0;
            var seenKeys = new HashSet<string>(StringComparer.Ordinal);
            for (var i = 0; i < listProp.arraySize; i++)
            {
                var component =
                    listProp.GetArrayElementAtIndex(i).objectReferenceValue as MonoBehaviour;
                if (component == null)
                {
                    continue;
                }

                if (!(component is T typed))
                {
                    EditorGUILayout.HelpBox(
                        $"{listLabel}[{i}] ('{component.GetType().Name}' on '{component.name}') "
                            + $"does not implement {typeof(T).Name}.",
                        MessageType.Error
                    );
                    continue;
                }

                validCount++;
                var key = getKey(typed);
                if (string.IsNullOrWhiteSpace(key))
                {
                    EditorGUILayout.HelpBox(
                        $"{listLabel}[{i}] ('{component.GetType().Name}') has an empty {keyLabel}.",
                        MessageType.Warning
                    );
                }
                else if (!seenKeys.Add(key))
                {
                    EditorGUILayout.HelpBox(
                        $"Duplicate {keyLabel} '{key}' in {listLabel}; later entries overwrite earlier ones.",
                        MessageType.Warning
                    );
                }
            }

            if (validCount == 0)
            {
                EditorGUILayout.HelpBox(
                    $"Assign at least one {typeof(T).Name} component to {listLabel}.",
                    MessageType.Info
                );
            }
        }

        static void AutoPopulate(ScholaAgent agent, bool includeChildren)
        {
            var sensors = new List<ISensor>();
            var actuators = new List<IActuator>();

            CollectOnObject(agent.gameObject, sensors, actuators);
            if (includeChildren)
            {
                CollectInChildren(agent.transform, sensors, actuators);
            }

            Undo.RecordObject(agent, "Auto-Populate ScholaAgent");
            agent.SetSensors(sensors);
            agent.SetActuators(actuators);
            EditorUtility.SetDirty(agent);
        }

        static void CollectOnObject(
            GameObject gameObject,
            List<ISensor> sensors,
            List<IActuator> actuators
        )
        {
            foreach (var sensor in gameObject.GetComponents<ISensor>())
            {
                if (sensor is MonoBehaviour)
                {
                    sensors.Add(sensor);
                }
            }

            foreach (var actuator in gameObject.GetComponents<IActuator>())
            {
                if (actuator is MonoBehaviour)
                {
                    actuators.Add(actuator);
                }
            }
        }

        static void CollectInChildren(
            Transform parent,
            List<ISensor> sensors,
            List<IActuator> actuators
        )
        {
            for (var i = 0; i < parent.childCount; i++)
            {
                var child = parent.GetChild(i);
                if (child.GetComponent<ScholaAgent>() != null)
                {
                    continue;
                }

                CollectOnObject(child.gameObject, sensors, actuators);
                CollectInChildren(child, sensors, actuators);
            }
        }
    }
}
