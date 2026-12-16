// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Text;
using UnityEngine;

namespace AMD.Schola
{
    /// <summary>
    /// Agent that defines observation/action spaces from sensors and actuators,
    /// aggregates Observe into a DictPoint, and fans out Act to actuators.
    /// Sensors and actuators are any MonoBehaviour components implementing
    /// <see cref="ISensor"/> or <see cref="IActuator"/>.
    /// </summary>
    /// <remarks>
    /// Duplicate <see cref="ISensor.ObservationKey"/> or <see cref="IActuator.ActionKey"/> values
    /// are allowed but warn. The last component with a given key wins.
    /// </remarks>
    [DisallowMultipleComponent]
    [AddComponentMenu("Schola/Schola Agent")]
    public sealed class ScholaAgent : MonoBehaviour, IAgent
    {
        // Unity cannot serialize interface-typed lists. The field names must not change, so
        // scenes saved with the earlier PositionSensor / TranslateActuator lists still load.
        [SerializeField, Tooltip("Components implementing ISensor.")]
        List<MonoBehaviour> m_Sensors = new List<MonoBehaviour>();

        [SerializeField, Tooltip("Components implementing IActuator.")]
        List<MonoBehaviour> m_Actuators = new List<MonoBehaviour>();

        internal int ConfigurationVersion { get; private set; }

        /// <summary>
        /// Assigned sensors in order. Empty or destroyed slots are <c>null</c>.
        /// </summary>
        /// <exception cref="InvalidOperationException">A slot holds a component that is not an <see cref="ISensor"/>.</exception>
        public IReadOnlyList<ISensor> Sensors => Resolve<ISensor>(m_Sensors, nameof(Sensors));

        /// <summary>
        /// Assigned actuators in order. Empty or destroyed slots are <c>null</c>.
        /// </summary>
        /// <exception cref="InvalidOperationException">A slot holds a component that is not an <see cref="IActuator"/>.</exception>
        public IReadOnlyList<IActuator> Actuators =>
            Resolve<IActuator>(m_Actuators, nameof(Actuators));

        /// <exception cref="ArgumentException">A sensor is not a MonoBehaviour.</exception>
        public void SetSensors(IEnumerable<ISensor> sensors)
        {
            m_Sensors = ToComponents(sensors, nameof(sensors));
            ConfigurationVersion++;
        }

        /// <exception cref="ArgumentException">An actuator is not a MonoBehaviour.</exception>
        public void SetActuators(IEnumerable<IActuator> actuators)
        {
            m_Actuators = ToComponents(actuators, nameof(actuators));
            ConfigurationVersion++;
        }

        /// <summary>
        /// Initialises every assigned sensor and actuator. Call once before the agent is used.
        /// Warns when the agent has no sensors or no actuators, since its spaces would be empty.
        /// </summary>
        public void Init()
        {
            var sensorCount = 0;
            foreach (var sensor in Sensors)
            {
                if (sensor != null)
                {
                    sensorCount++;
                }
            }

            var actuatorCount = 0;
            foreach (var actuator in Actuators)
            {
                if (actuator != null)
                {
                    actuatorCount++;
                }
            }

            if (sensorCount == 0)
            {
                Debug.LogWarning(
                    $"{nameof(ScholaAgent)} '{name}' has no sensors, so its observation space is empty.",
                    this
                );
            }

            if (actuatorCount == 0)
            {
                Debug.LogWarning(
                    $"{nameof(ScholaAgent)} '{name}' has no actuators, so its action space is empty.",
                    this
                );
            }

            foreach (var sensor in Sensors)
            {
                if (sensor != null)
                {
                    sensor.InitSensor();
                }
            }

            foreach (var actuator in Actuators)
            {
                if (actuator != null)
                {
                    actuator.InitActuator();
                }
            }
        }

        /// <summary>
        /// Builds the published observation space from attached sensors (DictSpace of sensor spaces).
        /// Duplicate <see cref="ISensor.ObservationKey"/> values warn and last-write-wins.
        /// </summary>
        /// <exception cref="InvalidOperationException">
        /// A sensor has a blank key or returns a null observation space.
        /// </exception>
        public Space Define()
        {
            var dictSpace = new DictSpace();
            foreach (var sensor in Sensors)
            {
                if (sensor == null)
                {
                    continue;
                }

                var key = RequireKey(sensor.ObservationKey, sensor, nameof(ISensor.ObservationKey));
                var space =
                    sensor.GetObservationSpace()
                    ?? throw new InvalidOperationException(
                        $"{nameof(ScholaAgent)} '{name}': {Describe(sensor)} returned a null observation space."
                    );

                if (dictSpace.Spaces.ContainsKey(key))
                {
                    Debug.LogWarning(
                        $"Duplicate observation key '{key}' on {nameof(ScholaAgent)} '{name}'; later sensor overwrites the earlier observation space entry.",
                        this
                    );
                }

                dictSpace.Spaces[key] = space;
            }

            return dictSpace;
        }

        /// <summary>
        /// Builds the published action space from attached actuators (DictSpace of actuator spaces).
        /// Duplicate <see cref="IActuator.ActionKey"/> values warn and last-write-wins.
        /// </summary>
        /// <exception cref="InvalidOperationException">
        /// An actuator has a blank key or returns a null action space.
        /// </exception>
        public Space DefineActionSpace()
        {
            var dictSpace = new DictSpace();
            foreach (var actuator in Actuators)
            {
                if (actuator == null)
                {
                    continue;
                }

                var key = RequireKey(actuator.ActionKey, actuator, nameof(IActuator.ActionKey));
                var space =
                    actuator.GetActionSpace()
                    ?? throw new InvalidOperationException(
                        $"{nameof(ScholaAgent)} '{name}': {Describe(actuator)} returned a null action space."
                    );

                if (dictSpace.Spaces.ContainsKey(key))
                {
                    Debug.LogWarning(
                        $"Duplicate action key '{key}' on {nameof(ScholaAgent)} '{name}'; later actuator overwrites the earlier action space entry.",
                        this
                    );
                }

                dictSpace.Spaces[key] = space;
            }

            return dictSpace;
        }

        /// <summary>
        /// Collects current observations from attached sensors into a DictPoint.
        /// Duplicate keys are resolved last-write-wins without a warning; <see cref="Define"/> warns about them.
        /// </summary>
        /// <exception cref="InvalidOperationException">
        /// A sensor has a blank key or returns a null observation.
        /// </exception>
        public Point Observe()
        {
            var dictPoint = new DictPoint();
            foreach (var sensor in Sensors)
            {
                if (sensor == null)
                {
                    continue;
                }

                var key = RequireKey(sensor.ObservationKey, sensor, nameof(ISensor.ObservationKey));
                var point =
                    sensor.CollectObservations()
                    ?? throw new InvalidOperationException(
                        $"{nameof(ScholaAgent)} '{name}': {Describe(sensor)} returned a null observation."
                    );
                dictPoint.Points[key] = point;
            }

            return dictPoint;
        }

        /// <summary>
        /// Checks that <paramref name="action"/> is a <see cref="DictPoint"/> whose keys and
        /// payloads match every attached actuator. Does not move anything.
        /// </summary>
        public void ValidateAction(Point action)
        {
            var actuators = EffectiveActuators();
            ValidateAgainst(action, actuators);
        }

        /// <summary>
        /// Applies a DictPoint action to attached actuators keyed by <see cref="IActuator.ActionKey"/>.
        /// Keys and payloads are checked before any actuator is applied so a bad action leaves the scene unchanged.
        /// </summary>
        public void Act(Point action)
        {
            var actuators = EffectiveActuators();
            ValidateAgainst(action, actuators);
            ApplyValidated((DictPoint)action, actuators);
        }

        /// <summary>
        /// Applies an action that already passed <see cref="ValidateAction"/>. Used by the environment
        /// binder so a step validates each agent once instead of twice.
        /// </summary>
        internal void ActValidated(Point action)
        {
            ApplyValidated(RequireDictPoint(action), EffectiveActuators());
        }

        void OnValidate()
        {
            if (!Application.isPlaying)
            {
                ConfigurationVersion++;
            }

            SnapSlots<ISensor>(m_Sensors, nameof(ISensor), nameof(Sensors));
            SnapSlots<IActuator>(m_Actuators, nameof(IActuator), nameof(Actuators));
        }

        /// <summary>
        /// When a GameObject was dragged into a slot, replace it with its single component that
        /// implements <typeparamref name="T"/>. Ambiguous or unusable slots are left alone with a warning.
        /// </summary>
        void SnapSlots<T>(List<MonoBehaviour> slots, string interfaceName, string listName)
            where T : class
        {
            if (slots == null)
            {
                return;
            }

            for (var i = 0; i < slots.Count; i++)
            {
                var component = slots[i];
                if (component == null || component is T)
                {
                    continue;
                }

                var matches = new List<MonoBehaviour>();
                foreach (var candidate in component.GetComponents<MonoBehaviour>())
                {
                    if (candidate != null && candidate is T)
                    {
                        matches.Add(candidate);
                    }
                }

                if (matches.Count == 1)
                {
                    slots[i] = matches[0];
                    Debug.Log(
                        $"{nameof(ScholaAgent)} '{name}' {listName}: replaced '{component.name}' with its {interfaceName} component '{matches[0].GetType().Name}'.",
                        this
                    );
                }
                else if (matches.Count > 1)
                {
                    Debug.LogWarning(
                        $"{nameof(ScholaAgent)} '{name}' {listName}: '{component.name}' has {matches.Count} components implementing {interfaceName}, so it cannot be replaced automatically. Drag the specific component into the slot instead.",
                        this
                    );
                }
                else
                {
                    Debug.LogWarning(
                        $"{nameof(ScholaAgent)} '{name}' {listName} has '{component.name}' ({component.GetType().Name}), which does not implement {interfaceName}.",
                        this
                    );
                }
            }
        }

        void ValidateAgainst(Point action, IReadOnlyList<IActuator> actuators)
        {
            var dictPoint = RequireDictPoint(action);

            foreach (var actuator in actuators)
            {
                if (
                    !dictPoint.Points.TryGetValue(actuator.ActionKey, out var nested)
                    || nested == null
                )
                {
                    throw new ArgumentException(
                        $"Missing action key '{actuator.ActionKey}'; expected keys: {FormatExpectedActionKeys(actuators)}.",
                        nameof(action)
                    );
                }
            }

            foreach (var actuator in actuators)
            {
                actuator.ValidateAction(dictPoint.Points[actuator.ActionKey]);
            }
        }

        static void ApplyValidated(DictPoint dictPoint, IReadOnlyList<IActuator> actuators)
        {
            foreach (var actuator in actuators)
            {
                actuator.TakeAction(dictPoint.Points[actuator.ActionKey]);
            }
        }

        /// <summary>
        /// Live actuators with one entry per key, in first-seen order. When keys repeat, the
        /// last actuator with that key wins, matching <see cref="DefineActionSpace"/>.
        /// </summary>
        public IReadOnlyList<IActuator> EffectiveActuators()
        {
            var result = new List<IActuator>();
            var indexByKey = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var actuator in Actuators)
            {
                if (actuator == null)
                {
                    continue;
                }

                var key = RequireKey(actuator.ActionKey, actuator, nameof(IActuator.ActionKey));
                if (indexByKey.TryGetValue(key, out var index))
                {
                    result[index] = actuator;
                }
                else
                {
                    indexByKey.Add(key, result.Count);
                    result.Add(actuator);
                }
            }

            return result;
        }

        string RequireKey(string key, object component, string keyPropertyName)
        {
            if (string.IsNullOrWhiteSpace(key))
            {
                throw new InvalidOperationException(
                    $"{nameof(ScholaAgent)} '{name}': {Describe(component)} has an empty {keyPropertyName}. Give it a unique key."
                );
            }

            return key;
        }

        static string Describe(object component)
        {
            if (component is UnityEngine.Object unityObject)
            {
                return $"'{unityObject.name}' ({component.GetType().Name})";
            }

            return component == null ? "null" : component.GetType().Name;
        }

        List<T> Resolve<T>(List<MonoBehaviour> components, string listName)
            where T : class
        {
            var error = FindTypeError<T>(components, listName);
            if (error != null)
            {
                throw new InvalidOperationException(error);
            }

            var resolved = new List<T>(components?.Count ?? 0);
            if (components == null)
            {
                return resolved;
            }

            foreach (var component in components)
            {
                // Unity's == also treats destroyed components as null.
                resolved.Add(component == null ? null : (T)(object)component);
            }

            return resolved;
        }

        string FindTypeError<T>(List<MonoBehaviour> components, string listName)
            where T : class
        {
            if (components == null)
            {
                return null;
            }

            foreach (var component in components)
            {
                if (component != null && !(component is T))
                {
                    return $"{nameof(ScholaAgent)} '{name}' {listName} has '{component.name}' ({component.GetType().Name}), which does not implement {typeof(T).Name}.";
                }
            }

            return null;
        }

        static List<MonoBehaviour> ToComponents<T>(IEnumerable<T> items, string paramName)
            where T : class
        {
            if (items == null)
            {
                throw new ArgumentNullException(paramName);
            }

            var components = new List<MonoBehaviour>();
            foreach (var item in items)
            {
                if (item == null)
                {
                    components.Add(null);
                    continue;
                }

                if (!(item is MonoBehaviour component))
                {
                    throw new ArgumentException(
                        $"{typeof(T).Name} {item.GetType().Name} must be a MonoBehaviour so it can be saved on {nameof(ScholaAgent)}.",
                        paramName
                    );
                }

                components.Add(component);
            }

            return components;
        }

        static DictPoint RequireDictPoint(Point action)
        {
            if (action == null)
            {
                throw new ArgumentNullException(nameof(action));
            }

            if (!(action is DictPoint dictPoint))
            {
                throw new ArgumentException(
                    $"Expected {nameof(DictPoint)}, got {action.GetType().Name}.",
                    nameof(action)
                );
            }

            return dictPoint;
        }

        static string FormatExpectedActionKeys(IReadOnlyList<IActuator> actuators)
        {
            var builder = new StringBuilder();
            foreach (var actuator in actuators)
            {
                if (builder.Length > 0)
                {
                    builder.Append(", ");
                }

                builder.Append(actuator.ActionKey);
            }

            return builder.Length > 0 ? builder.ToString() : "(none)";
        }
    }
}
