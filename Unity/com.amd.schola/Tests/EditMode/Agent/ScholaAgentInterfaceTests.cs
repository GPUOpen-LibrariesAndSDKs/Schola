// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text.RegularExpressions;
using AMD.Schola;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Agent
{
    /// <summary>
    /// ScholaAgent composes any ISensor / IActuator component, not only PositionSensor and
    /// TranslateActuator.
    /// </summary>
    public sealed class ScholaAgentInterfaceTests
    {
        const float Tolerance = 1e-5f;
        const string ConstantKey = "constant";
        const string RecordKey = "record";
        const string PositionKey = "position";
        const string TranslateKey = "translate";

        GameObject m_Root;

        [SetUp]
        public void SetUp()
        {
            m_Root = new GameObject("ScholaAgentInterfaceTests");
        }

        [TearDown]
        public void TearDown()
        {
            if (m_Root != null)
            {
                UnityEngine.Object.DestroyImmediate(m_Root);
            }
        }

        [Test]
        public void CustomSensorAndActuator_AreUsedUnderTheirKeys()
        {
            var agent = CreateAgent(out var sensor, out var actuator);
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { actuator });

            var observationSpace = (DictSpace)agent.Define();
            var actionSpace = (DictSpace)agent.DefineActionSpace();
            var observation = (DictPoint)agent.Observe();
            agent.Act(Action(RecordKey, 4f));

            Assert.That(observationSpace.Spaces.Keys, Is.EquivalentTo(new[] { ConstantKey }));
            Assert.That(actionSpace.Spaces.Keys, Is.EquivalentTo(new[] { RecordKey }));
            Assert.That(
                ((BoxPoint)observation.Points[ConstantKey]).Values[0],
                Is.EqualTo(sensor.Value)
            );
            Assert.That(actuator.Received, Is.EqualTo(new[] { 4f }));
        }

        [Test]
        public void CustomComponents_MixWithBuiltInComponents()
        {
            var agent = CreateAgent(out var sensor, out var actuator);
            var position = agent.gameObject.AddComponent<PositionSensor>();
            position.ObservationKey = PositionKey;
            var translate = agent.gameObject.AddComponent<TranslateActuator>();
            translate.ActionKey = TranslateKey;
            agent.SetSensors(new ISensor[] { position, sensor });
            agent.SetActuators(new IActuator[] { translate, actuator });

            var observation = (DictPoint)agent.Observe();
            agent.Act(
                new DictPoint
                {
                    Points =
                    {
                        [TranslateKey] = new BoxPoint { Values = { 1f, 2f, 3f } },
                        [RecordKey] = new BoxPoint { Values = { 5f } },
                    },
                }
            );

            Assert.That(
                observation.Points.Keys,
                Is.EquivalentTo(new[] { PositionKey, ConstantKey })
            );
            Assert.That(agent.transform.position.z, Is.EqualTo(3f).Within(Tolerance));
            Assert.That(actuator.Received, Is.EqualTo(new[] { 5f }));
        }

        [Test]
        public void Act_InvalidCustomPayload_MovesNoActuator()
        {
            var agent = CreateAgent(out _, out var actuator);
            var translate = agent.gameObject.AddComponent<TranslateActuator>();
            translate.ActionKey = TranslateKey;
            agent.SetActuators(new IActuator[] { translate, actuator });

            Assert.Throws<ArgumentException>(() =>
                agent.Act(
                    new DictPoint
                    {
                        Points =
                        {
                            [TranslateKey] = new BoxPoint { Values = { 1f, 2f, 3f } },
                            [RecordKey] = new BoxPoint { Values = { 1f, 2f } },
                        },
                    }
                )
            );

            Assert.That(agent.transform.position, Is.EqualTo(Vector3.zero));
            Assert.That(actuator.Received, Is.Empty);
        }

        [Test]
        public void ComponentThatIsNotASensor_ThrowsNamingIt()
        {
            var agent = CreateAgent(out _, out var actuator);
            SetSerializedList(agent, "m_Sensors", actuator);

            var error = Assert.Throws<InvalidOperationException>(() => agent.Define());

            Assert.That(error.Message, Does.Contain(nameof(RecordingActuator)));
            Assert.That(error.Message, Does.Contain(nameof(ISensor)));
            Assert.Throws<InvalidOperationException>(() => _ = agent.Sensors);
        }

        [Test]
        public void ComponentThatIsNotAnActuator_ThrowsNamingIt()
        {
            var agent = CreateAgent(out var sensor, out _);
            SetSerializedList(agent, "m_Actuators", sensor);

            var error = Assert.Throws<InvalidOperationException>(() => agent.DefineActionSpace());

            Assert.That(error.Message, Does.Contain(nameof(ConstantSensor)));
            Assert.That(error.Message, Does.Contain(nameof(IActuator)));
        }

        [Test]
        public void SetSensors_NonMonoBehaviour_Throws()
        {
            var agent = CreateAgent(out _, out _);

            Assert.Throws<ArgumentException>(() =>
                agent.SetSensors(new ISensor[] { new PlainSensor() })
            );
        }

        [Test]
        public void SetActuators_NonMonoBehaviour_Throws()
        {
            var agent = CreateAgent(out _, out _);

            Assert.Throws<ArgumentException>(() =>
                agent.SetActuators(new IActuator[] { new PlainActuator() })
            );
        }

        [Test]
        public void DestroyedComponents_AreSkipped()
        {
            var agent = CreateAgent(out var sensor, out var actuator);
            var position = agent.gameObject.AddComponent<PositionSensor>();
            position.ObservationKey = PositionKey;
            agent.SetSensors(new ISensor[] { sensor, position });
            agent.SetActuators(new IActuator[] { actuator });

            UnityEngine.Object.DestroyImmediate(sensor);
            UnityEngine.Object.DestroyImmediate(actuator);

            Assert.That(agent.Sensors[0], Is.Null);
            Assert.That(
                ((DictSpace)agent.Define()).Spaces.Keys,
                Is.EquivalentTo(new[] { PositionKey })
            );
            Assert.That(((DictSpace)agent.DefineActionSpace()).Spaces, Is.Empty);
            Assert.DoesNotThrow(() => agent.Act(new DictPoint()));
        }

        [Test]
        public void Reset_RestoresPoseOfCustomActuatorOnSibling()
        {
            var environment = m_Root.AddComponent<SingleAgentEnvironment>();
            var agent = CreateAgent(out var sensor, out _);
            var sibling = new GameObject("SiblingActuator");
            sibling.transform.SetParent(m_Root.transform);
            sibling.transform.localPosition = new Vector3(2f, 0f, 0f);
            var mover = sibling.AddComponent<MovingActuator>();
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { mover });
            environment.SetAgent(agent);
            var training = environment.AsTrainingEnvironment();

            training.Initialize();
            training.Step(
                new Dictionary<string, Point>
                {
                    [SingleAgentAdapter.DefaultAgentId] = Action(RecordKey, 7f),
                }
            );
            Assert.That(sibling.transform.localPosition.x, Is.EqualTo(9f).Within(Tolerance));

            training.Reset();

            Assert.That(sibling.transform.localPosition.x, Is.EqualTo(2f).Within(Tolerance));
        }

        [Test]
        public void EmptyObservationOrActionKey_ThrowsClearError()
        {
            var agentGo = new GameObject("AgentEmptyKeys");
            agentGo.transform.SetParent(m_Root.transform);
            var sensor = agentGo.AddComponent<PositionSensor>();
            sensor.ObservationKey = "";
            var actuator = agentGo.AddComponent<TranslateActuator>();
            actuator.ActionKey = null;
            var agent = agentGo.AddComponent<ScholaAgent>();
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { actuator });

            Assert.Throws<InvalidOperationException>(() => agent.Define());
            Assert.Throws<InvalidOperationException>(() => agent.Observe());
            Assert.Throws<InvalidOperationException>(() => agent.DefineActionSpace());
            Assert.Throws<InvalidOperationException>(() => agent.Act(new DictPoint()));
        }

        [Test]
        public void Init_InitialisesEverySensorAndActuator()
        {
            var agent = CreateAgent(out var sensor, out var actuator);
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { actuator });

            agent.Init();

            Assert.That(sensor.InitCalls, Is.EqualTo(1));
            Assert.That(actuator.InitCalls, Is.EqualTo(1));
        }

        [Test]
        public void Init_WithoutSensorsOrActuators_WarnsForEach()
        {
            var agentGo = new GameObject("EmptyAgent");
            agentGo.transform.SetParent(m_Root.transform);
            var agent = agentGo.AddComponent<ScholaAgent>();

            LogAssert.Expect(LogType.Warning, new Regex("has no sensors"));
            LogAssert.Expect(LogType.Warning, new Regex("has no actuators"));
            agent.Init();
        }

        [Test]
        public void SimpleStepperInit_InitialisesScholaAgentComponents()
        {
            var agent = CreateAgent(out var sensor, out var actuator);
            agent.SetSensors(new ISensor[] { sensor });
            agent.SetActuators(new IActuator[] { actuator });
            var stepper = new SimpleStepper();

            var ok = stepper.Init(new IAgent[] { agent }, new AcceptingPolicy());

            Assert.That(ok, Is.True);
            Assert.That(sensor.InitCalls, Is.EqualTo(1));
            Assert.That(actuator.InitCalls, Is.EqualTo(1));
        }

        [Test]
        public void DuplicateObservationKey_WarnsAndLastSensorWins()
        {
            var agent = CreateAgent(out var first, out _);
            var second = agent.gameObject.AddComponent<ConstantSensor>();
            first.Value = 1f;
            second.Value = 9f;
            agent.SetSensors(new ISensor[] { first, second });

            LogAssert.Expect(LogType.Warning, new Regex("Duplicate observation key 'constant'"));
            var space = (DictSpace)agent.Define();
            var observation = (DictPoint)agent.Observe();

            Assert.That(space.Spaces.Keys, Is.EquivalentTo(new[] { ConstantKey }));
            Assert.That(
                ((BoxPoint)observation.Points[ConstantKey]).Values[0],
                Is.EqualTo(9f).Within(Tolerance)
            );
        }

        [Test]
        public void DuplicateActionKey_LastActuatorValidatesAndActs()
        {
            var agent = CreateAgent(out _, out var recording);
            var bounded = agent.gameObject.AddComponent<BoundedActuator>();

            // Bounded comes first, so the later unbounded actuator owns the key.
            agent.SetActuators(new IActuator[] { bounded, recording });
            agent.Act(Action(RecordKey, 4f));

            Assert.That(recording.Received, Is.EqualTo(new[] { 4f }));
            Assert.That(bounded.Received, Is.Empty);

            // Reversed, the bounded actuator owns the key and rejects 4. Nothing moves.
            agent.SetActuators(new IActuator[] { recording, bounded });
            Assert.Throws<ArgumentException>(() => agent.Act(Action(RecordKey, 4f)));
            Assert.That(recording.Received, Has.Count.EqualTo(1));
            Assert.That(bounded.Received, Is.Empty);
        }

        [Test]
        public void BlankObservationKey_ThrowsNamingComponent()
        {
            var agent = CreateAgent(out _, out _);
            agent.gameObject.AddComponent<KeylessSensor>();
            agent.SetSensors(new ISensor[] { agent.gameObject.GetComponent<KeylessSensor>() });

            var defineError = Assert.Throws<InvalidOperationException>(() => agent.Define());
            Assert.That(defineError.Message, Does.Contain("ObservationKey"));
            Assert.That(defineError.Message, Does.Contain(nameof(KeylessSensor)));

            Assert.Throws<InvalidOperationException>(() => agent.Observe());
        }

        [Test]
        public void BlankActionKey_ThrowsNamingComponent()
        {
            var agent = CreateAgent(out _, out _);
            agent.gameObject.AddComponent<KeylessActuator>();
            agent.SetActuators(
                new IActuator[] { agent.gameObject.GetComponent<KeylessActuator>() }
            );

            var defineError = Assert.Throws<InvalidOperationException>(() =>
                agent.DefineActionSpace()
            );
            Assert.That(defineError.Message, Does.Contain("ActionKey"));
            Assert.That(defineError.Message, Does.Contain(nameof(KeylessActuator)));

            Assert.Throws<InvalidOperationException>(() => agent.Act(new DictPoint()));
        }

        [Test]
        public void NullObservationSpace_Throws()
        {
            var agent = CreateAgent(out _, out _);
            agent.gameObject.AddComponent<NullSpaceSensor>();
            agent.SetSensors(new ISensor[] { agent.gameObject.GetComponent<NullSpaceSensor>() });

            var error = Assert.Throws<InvalidOperationException>(() => agent.Define());
            Assert.That(error.Message, Does.Contain("null observation space"));
        }

        [Test]
        public void OnValidate_SnapsGameObjectToItsSingleSensor()
        {
            var agent = CreateAgent(out var sensor, out _);
            // Simulates dropping the agent's own GameObject into the sensor list.
            SetSerializedList(agent, "m_Sensors", agent);

            InvokeOnValidate(agent);

            Assert.That(GetSerializedList(agent, "m_Sensors")[0], Is.SameAs(sensor));
        }

        [Test]
        public void OnValidate_AmbiguousGameObject_IsLeftAloneWithWarning()
        {
            var agent = CreateAgent(out _, out _);
            agent.gameObject.AddComponent<ConstantSensor>();
            SetSerializedList(agent, "m_Sensors", agent);

            LogAssert.Expect(LogType.Warning, new Regex("cannot be replaced automatically"));
            InvokeOnValidate(agent);

            Assert.That(GetSerializedList(agent, "m_Sensors")[0], Is.SameAs(agent));
        }

        ScholaAgent CreateAgent(out ConstantSensor sensor, out RecordingActuator actuator)
        {
            var agentGo = new GameObject("Agent");
            agentGo.transform.SetParent(m_Root.transform);
            sensor = agentGo.AddComponent<ConstantSensor>();
            actuator = agentGo.AddComponent<RecordingActuator>();
            return agentGo.AddComponent<ScholaAgent>();
        }

        static DictPoint Action(string key, float value)
        {
            return new DictPoint { Points = { [key] = new BoxPoint { Values = { value } } } };
        }

        static void SetSerializedList(ScholaAgent agent, string field, MonoBehaviour component)
        {
            typeof(ScholaAgent)
                .GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
                .SetValue(agent, new List<MonoBehaviour> { component });
        }

        static List<MonoBehaviour> GetSerializedList(ScholaAgent agent, string field)
        {
            return (List<MonoBehaviour>)
                typeof(ScholaAgent)
                    .GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
                    .GetValue(agent);
        }

        static void InvokeOnValidate(ScholaAgent agent)
        {
            typeof(ScholaAgent)
                .GetMethod("OnValidate", BindingFlags.Instance | BindingFlags.NonPublic)
                .Invoke(agent, null);
        }

        static BoxSpace OneValueSpace()
        {
            var space = new BoxSpace();
            space.Dimensions.Add(new BoxSpaceDimension(-10f, 10f));
            return space;
        }

        static float ReadOneValue(Point action)
        {
            if (!(action is BoxPoint box) || box.Values.Count != 1)
            {
                throw new ArgumentException("Expected one value.", nameof(action));
            }

            return box.Values[0];
        }

        public sealed class AcceptingPolicy : IPolicy
        {
            public bool Init(InteractionDefinition definition) => true;

            public bool Think(Point observations, out Point actions)
            {
                actions = new DictPoint();
                return true;
            }
        }

        public sealed class ConstantSensor : MonoBehaviour, ISensor
        {
            public float Value = 3.5f;
            public int InitCalls;

            public string ObservationKey => ConstantKey;

            public void InitSensor() => InitCalls++;

            public Space GetObservationSpace() => OneValueSpace();

            public Point CollectObservations() => new BoxPoint { Values = { Value } };
        }

        public sealed class RecordingActuator : MonoBehaviour, IActuator
        {
            public readonly List<float> Received = new List<float>();
            public int InitCalls;

            public string ActionKey => RecordKey;

            public void InitActuator() => InitCalls++;

            public Space GetActionSpace() => OneValueSpace();

            public void ValidateAction(Point action) => ReadOneValue(action);

            public void TakeAction(Point action) => Received.Add(ReadOneValue(action));
        }

        public sealed class BoundedActuator : MonoBehaviour, IActuator
        {
            public readonly List<float> Received = new List<float>();

            public string ActionKey => RecordKey;

            public void InitActuator() { }

            public Space GetActionSpace() => OneValueSpace();

            public void ValidateAction(Point action)
            {
                if (ReadOneValue(action) > 1f)
                {
                    throw new ArgumentException(
                        "Bounded actuator accepts at most 1.",
                        nameof(action)
                    );
                }
            }

            public void TakeAction(Point action)
            {
                ValidateAction(action);
                Received.Add(ReadOneValue(action));
            }
        }

        public sealed class KeylessSensor : MonoBehaviour, ISensor
        {
            public string ObservationKey => null;

            public void InitSensor() { }

            public Space GetObservationSpace() => OneValueSpace();

            public Point CollectObservations() => new BoxPoint { Values = { 0f } };
        }

        public sealed class KeylessActuator : MonoBehaviour, IActuator
        {
            public string ActionKey => "   ";

            public void InitActuator() { }

            public Space GetActionSpace() => OneValueSpace();

            public void ValidateAction(Point action) => ReadOneValue(action);

            public void TakeAction(Point action) { }
        }

        public sealed class NullSpaceSensor : MonoBehaviour, ISensor
        {
            public string ObservationKey => ConstantKey;

            public void InitSensor() { }

            public Space GetObservationSpace() => null;

            public Point CollectObservations() => new BoxPoint { Values = { 0f } };
        }

        public sealed class MovingActuator : MonoBehaviour, IActuator
        {
            public string ActionKey => RecordKey;

            public void InitActuator() { }

            public Space GetActionSpace() => OneValueSpace();

            public void ValidateAction(Point action) => ReadOneValue(action);

            public void TakeAction(Point action) =>
                transform.localPosition += new Vector3(ReadOneValue(action), 0f, 0f);
        }

        public sealed class PlainSensor : ISensor
        {
            public string ObservationKey => ConstantKey;

            public void InitSensor() { }

            public Space GetObservationSpace() => OneValueSpace();

            public Point CollectObservations() => new BoxPoint { Values = { 0f } };
        }

        public sealed class PlainActuator : IActuator
        {
            public string ActionKey => RecordKey;

            public void InitActuator() { }

            public Space GetActionSpace() => OneValueSpace();

            public void ValidateAction(Point action) => ReadOneValue(action);

            public void TakeAction(Point action) { }
        }
    }
}
