// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using AMD.Schola.Training;
using Grpc.Core;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace AMD.Schola.Tests.Training
{
    public sealed class GrpcTrainingServerTests
    {
        static ScholaAgent AddTranslateAgent(GameObject parent, string name, string observationKey)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent.transform);
            var sensor = go.AddComponent<PositionSensor>();
            sensor.ObservationKey = observationKey;
            var actuator = go.AddComponent<TranslateActuator>();
            actuator.MaxDisplacement = 1;
            var agent = go.AddComponent<ScholaAgent>();
            agent.SetSensors(new[] { sensor });
            agent.SetActuators(new[] { actuator });
            return agent;
        }

        static void SetSerializedField(object target, string fieldName, object value)
        {
            var field = target
                .GetType()
                .GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.That(field, Is.Not.Null, fieldName);
            field.SetValue(target, value);
        }

        static T Exchange<T>(
            GrpcTrainingServer server,
            Func<global::Schola.GymService.GymServiceClient, AsyncUnaryCall<T>> call
        )
        {
            var channel = new Channel("127.0.0.1", server.BoundPort, ChannelCredentials.Insecure);
            try
            {
                var client = new global::Schola.GymService.GymServiceClient(channel);
                var reply = call(client).ResponseAsync;
                var timer = Stopwatch.StartNew();
                while (!reply.IsCompleted && timer.Elapsed.TotalSeconds < 5)
                {
                    server.PumpRequests();
                    Thread.Sleep(1);
                }
                Assert.That(reply.IsCompleted, Is.True, "gRPC call did not complete");
                return reply.GetAwaiter().GetResult();
            }
            finally
            {
                try
                {
                    channel.ShutdownAsync().Wait(1000);
                }
                catch
                {
                    // Ignore shutdown races after StopServer.
                }
            }
        }

        static object RequestQueue(GrpcTrainingServer server)
        {
            var field = typeof(GrpcTrainingServer).GetField(
                "m_Requests",
                BindingFlags.Instance | BindingFlags.NonPublic
            );
            return field.GetValue(server);
        }

        static int QueuedRequests(GrpcTrainingServer server) =>
            ((System.Collections.ICollection)RequestQueue(server)).Count;

        [Test]
        public void NativeLoadFailuresExplainRepairAndArm64Fallback()
        {
            var describe = typeof(GrpcTrainingServer).GetMethod(
                "StartupErrorMessage",
                BindingFlags.Static | BindingFlags.NonPublic
            );
            foreach (
                var failure in new Exception[]
                {
                    new DllNotFoundException("missing native plugin"),
                    new BadImageFormatException("wrong architecture"),
                    new EntryPointNotFoundException("incompatible ABI"),
                }
            )
            {
                var wrapped = new TypeInitializationException("NativeExtension", failure);
                var message = (string)describe.Invoke(null, new object[] { wrapped });
                Assert.That(message, Does.Contain("native gRPC plugin is missing or incompatible"));
                Assert.That(message, Does.Contain("restart Unity"));
                Assert.That(message, Does.Contain(failure.Message));
                if (
                    RuntimeInformation.IsOSPlatform(OSPlatform.OSX)
                    && RuntimeInformation.ProcessArchitecture == Architecture.Arm64
                )
                    Assert.That(message, Does.Contain("Rosetta"));
            }
            var unrelated = new TypeInitializationException(
                "Task",
                new InvalidOperationException("task setup failed")
            );
            Assert.That(
                describe.Invoke(null, new object[] { unrelated }),
                Is.EqualTo("task setup failed")
            );
        }

        [Test]
        public void AutomaticTrainerLaunchFailureKeepsServerAvailableForManualConnection()
        {
            var go = new GameObject("GrpcMissingPython");
            var environment = go.AddComponent<SingleAgentEnvironment>();
            environment.SetAgent(AddTranslateAgent(go, "Agent", "position"));
            var server = go.AddComponent<GrpcTrainingServer>();
            SetSerializedField(server, "m_Port", 0);
            server.RunScriptOnPlay = true;
            server.ScriptSettings.EnvType = PythonEnvironmentType.CustomPythonPath;
            server.ScriptSettings.CustomPythonPath = Path.Combine(
                Path.GetTempPath(),
                Guid.NewGuid().ToString("N"),
                "missing-python"
            );
            try
            {
                LogAssert.Expect(LogType.Error, new Regex("LaunchableScript: Could not launch"));
                LogAssert.Expect(LogType.Error, new Regex("trainer could not start"));
                server.StartServer();
                Assert.That(server.IsRunning, Is.True);
                Assert.That(server.IsScriptRunning, Is.False);
                Assert.That(server.LastConnectionError, Does.Contain("connect a trainer manually"));
                var response = Exchange(
                    server,
                    client =>
                        client.StartGymConnectorAsync(new global::Schola.GymConnectorStartRequest())
                );
                Assert.That(response, Is.Not.Null);
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartServer_UsesAdmissionLockAndAcceptsAWaitingTrainer()
        {
            var go = new GameObject("GrpcStartupRace");
            var server = go.AddComponent<GrpcTrainingServer>();
            var ready = new ManualResetEventSlim();
            Task gateHolder = null;
            Channel channel = null;
            AsyncUnaryCall<global::Schola.GymConnectorStartResponse> call = null;
            try
            {
                int port;
                var listener = new TcpListener(IPAddress.Loopback, 0);
                listener.Start();
                try
                {
                    port = ((IPEndPoint)listener.LocalEndpoint).Port;
                }
                finally
                {
                    listener.Stop();
                }
                channel = new Channel("127.0.0.1", port, ChannelCredentials.Insecure);
                var client = new global::Schola.GymService.GymServiceClient(channel);
                call = client.StartGymConnectorAsync(
                    new global::Schola.GymConnectorStartRequest(),
                    new CallOptions(deadline: DateTime.UtcNow.AddSeconds(15)).WithWaitForReady(true)
                );
                var gate = typeof(GrpcTrainingServer)
                    .GetField("m_RequestLock", BindingFlags.Instance | BindingFlags.NonPublic)
                    .GetValue(server);
                var transport = typeof(GrpcTrainingServer).GetField(
                    "m_GrpcServer",
                    BindingFlags.Instance | BindingFlags.NonPublic
                );
                gateHolder = Task.Run(() =>
                {
                    lock (gate)
                    {
                        ready.Set();
                        Assert.That(
                            SpinWait.SpinUntil(() => transport.GetValue(server) != null, 5000),
                            Is.True,
                            "Startup did not reach transport creation."
                        );
                        // Startup is still on Unity's main thread. Holding the admission
                        // gate must keep native Start/readiness publication from completing.
                        Assert.That(
                            SpinWait.SpinUntil(() => server.IsRunning, 200),
                            Is.False,
                            "Startup bypassed the request-admission lock."
                        );
                        Assert.That(server.BoundPort, Is.Zero);
                        Assert.That(call.ResponseAsync.IsCompleted, Is.False);
                    }
                });
                Assert.That(ready.Wait(5000), Is.True);
                server.StartServer(new RecordingEnvironment(1, 1), port);
                gateHolder.GetAwaiter().GetResult();
                var timer = Stopwatch.StartNew();
                while (!call.ResponseAsync.IsCompleted && timer.Elapsed.TotalSeconds < 5)
                {
                    server.PumpRequests();
                    Thread.Sleep(1);
                }
                Assert.That(call.ResponseAsync.IsCompleted, Is.True);
                Assert.DoesNotThrow(() => call.ResponseAsync.GetAwaiter().GetResult());
                Assert.That(server.IsRunning, Is.True);
                Assert.That(server.BoundPort, Is.EqualTo(port));
            }
            finally
            {
                // Only the gate-holder reads managed lifecycle fields off-thread;
                // server startup, environment work and shutdown stay on the main thread.
                try
                {
                    gateHolder?.GetAwaiter().GetResult();
                }
                finally
                {
                    call?.Dispose();
                    server.StopServer();
                    channel?.ShutdownAsync().GetAwaiter().GetResult();
                    ready.Dispose();
                    UnityEngine.Object.DestroyImmediate(go);
                }
            }
        }

        [TestCase(1)]
        [TestCase(8)]
        public void StopServer_CancelsQueuedRpcsPromptlyAndAllowsSamePortRestart(int count)
        {
            var go = new GameObject("GrpcPendingShutdown");
            var server = go.AddComponent<GrpcTrainingServer>();
            Channel channel = null;
            var calls = new List<AsyncUnaryCall<global::Schola.GymConnectorStartResponse>>();
            try
            {
                var environment = new RecordingEnvironment(1, 1);
                server.StartServer(environment, 0);
                var port = server.BoundPort;
                channel = new Channel("127.0.0.1", port, ChannelCredentials.Insecure);
                var client = new global::Schola.GymService.GymServiceClient(channel);
                for (var i = 0; i < count; i++)
                    calls.Add(
                        client.StartGymConnectorAsync(
                            new global::Schola.GymConnectorStartRequest(),
                            deadline: DateTime.UtcNow.AddSeconds(10)
                        )
                    );

                // Wait for real network handlers to enqueue, without pumping Unity work.
                Assert.That(
                    SpinWait.SpinUntil(() => QueuedRequests(server) == count, 5000),
                    Is.True,
                    "RPCs did not reach Unity's request queue."
                );
                var replies = ((System.Collections.IEnumerable)RequestQueue(server))
                    .Cast<object>()
                    .Select(pending =>
                        (
                            (TaskCompletionSource<object>)
                                pending.GetType().GetField("Reply").GetValue(pending)
                        ).Task
                    )
                    .ToArray();
                var timer = Stopwatch.StartNew();
                server.StopServer();
                timer.Stop();
                Assert.That(
                    timer.Elapsed,
                    Is.LessThan(TimeSpan.FromMilliseconds(900)),
                    "Stopping queued RPCs should not wait for the old one-second shutdown timeout."
                );
                Assert.That(server.IsRunning, Is.False);
                Assert.That(server.BoundPort, Is.Zero);
                Assert.That(QueuedRequests(server), Is.Zero);
                Assert.That(server.LastConnectionError, Is.Null);
                foreach (var reply in replies)
                {
                    Assert.That(reply.IsFaulted, Is.True);
                    var error = Assert.Throws<RpcException>(() => reply.GetAwaiter().GetResult());
                    Assert.That(error.StatusCode, Is.EqualTo(StatusCode.Cancelled));
                }
                foreach (var call in calls)
                {
                    Assert.That(
                        SpinWait.SpinUntil(() => call.ResponseAsync.IsCompleted, 5000),
                        Is.True
                    );
                    var error = Assert.Throws<RpcException>(() =>
                        call.ResponseAsync.GetAwaiter().GetResult()
                    );
                    // The pending reply is Cancelled above. Native forced shutdown can
                    // close the transport before that status reaches the remote client.
                    Assert.That(
                        error.StatusCode,
                        Is.EqualTo(StatusCode.Cancelled).Or.EqualTo(StatusCode.Unavailable)
                    );
                }

                server.StartServer(environment, port);
                Assert.That(server.BoundPort, Is.EqualTo(port));
                Exchange(
                    server,
                    connection =>
                        connection.StartGymConnectorAsync(
                            new global::Schola.GymConnectorStartRequest()
                        )
                );
                server.StopServer();
                server.StopServer(); // Unity can call both OnDisable and OnDestroy.
                Assert.That(server.LastConnectionError, Is.Null);
            }
            finally
            {
                foreach (var call in calls)
                    call.Dispose();
                server.StopServer();
                channel?.ShutdownAsync().GetAwaiter().GetResult();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StopServer_ForceClosesAnOutstandingHandlerAndReleasesItsPort()
        {
            var go = new GameObject("GrpcForcedShutdown");
            var server = go.AddComponent<GrpcTrainingServer>();
            var entered = new ManualResetEventSlim();
            var release = new TaskCompletionSource<byte[]>(
                TaskCreationOptions.RunContinuationsAsynchronously
            );
            Channel channel = null;
            AsyncUnaryCall<byte[]> call = null;
            try
            {
                var marshaller = Marshallers.Create<byte[]>(value => value, value => value);
                var method = new Method<byte[], byte[]>(
                    MethodType.Unary,
                    "ShutdownTest",
                    "Wait",
                    marshaller,
                    marshaller
                );
                var service = ServerServiceDefinition
                    .CreateBuilder()
                    .AddMethod(
                        method,
                        async (byte[] request, ServerCallContext context) =>
                        {
                            entered.Set();
                            return await release.Task.ConfigureAwait(false);
                        }
                    )
                    .Build();
                var transport = new Server
                {
                    Services = { service },
                    Ports = { new ServerPort("127.0.0.1", 0, ServerCredentials.Insecure) },
                };
                SetSerializedField(server, "m_GrpcServer", transport);
                transport.Start();
                var port = transport.Ports.Single().BoundPort;
                channel = new Channel("127.0.0.1", port, ChannelCredentials.Insecure);
                call = new DefaultCallInvoker(channel).AsyncUnaryCall(
                    method,
                    null,
                    new CallOptions(deadline: DateTime.UtcNow.AddSeconds(10)),
                    Array.Empty<byte>()
                );
                Assert.That(entered.Wait(5000), Is.True, "The outstanding handler did not start.");
                Assert.That(QueuedRequests(server), Is.Zero);

                // This deliberately uncooperative network handler cannot finish merely
                // by draining Unity's queue. A graceful-only shutdown waits a full second.
                var timer = Stopwatch.StartNew();
                server.StopServer();
                timer.Stop();
                Assert.That(timer.Elapsed, Is.LessThan(TimeSpan.FromMilliseconds(900)));
                Assert.That(transport.ShutdownTask.IsCompleted, Is.True);
                Assert.That(server.LastConnectionError, Is.Null);
                Assert.That(
                    SpinWait.SpinUntil(() => call.ResponseAsync.IsCompleted, 5000),
                    Is.True
                );
                Assert.Throws<RpcException>(() => call.ResponseAsync.GetAwaiter().GetResult());

                server.StartServer(new RecordingEnvironment(1, 1), port);
                Exchange(
                    server,
                    connection =>
                        connection.StartGymConnectorAsync(
                            new global::Schola.GymConnectorStartRequest()
                        )
                );
                Assert.That(server.BoundPort, Is.EqualTo(port));
            }
            finally
            {
                release.TrySetResult(Array.Empty<byte>());
                call?.Dispose();
                server.StopServer();
                channel?.ShutdownAsync().GetAwaiter().GetResult();
                entered.Dispose();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StoppedServer_RejectsLateCallbacksInsteadOfQueuingThem()
        {
            var go = new GameObject("GrpcStoppedCallback");
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                server.StopServer();
                var executed = false;
                Func<int> work = () =>
                {
                    executed = true;
                    return 1;
                };
                var method = typeof(GrpcTrainingServer)
                    .GetMethod("RunOnMainThread", BindingFlags.Instance | BindingFlags.NonPublic)
                    .MakeGenericMethod(typeof(int));
                var response = (Task<int>)method.Invoke(server, new object[] { null, work });
                Assert.That(response.IsCompleted, Is.True);
                var error = Assert.Throws<RpcException>(() => response.GetAwaiter().GetResult());
                Assert.That(error.StatusCode, Is.EqualTo(StatusCode.Cancelled));
                Assert.That(QueuedRequests(server), Is.Zero);
                server.PumpRequests();
                Assert.That(executed, Is.False);
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [TestCase(false)]
        [TestCase(true)]
        public void CancelledWork_ReturnsRpcCancelledRatherThanAnAggregateException(
            bool cancelReply
        )
        {
            var go = new GameObject("GrpcCancelledWork");
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                server.StartServer(new RecordingEnvironment(1, 1), 0);
                var executed = false;
                Func<int> work = () =>
                {
                    executed = true;
                    throw new OperationCanceledException("Cancelled environment work.");
                };
                var method = typeof(GrpcTrainingServer)
                    .GetMethod("RunOnMainThread", BindingFlags.Instance | BindingFlags.NonPublic)
                    .MakeGenericMethod(typeof(int));
                var response = (Task<int>)method.Invoke(server, new object[] { null, work });
                if (cancelReply)
                {
                    var pending = ((System.Collections.IEnumerable)RequestQueue(server))
                        .Cast<object>()
                        .Single();
                    var reply =
                        (TaskCompletionSource<object>)
                            pending.GetType().GetField("Reply").GetValue(pending);
                    reply.TrySetCanceled();
                }
                else
                    server.PumpRequests();

                Assert.That(SpinWait.SpinUntil(() => response.IsCompleted, 5000), Is.True);
                Assert.That(
                    response.IsFaulted,
                    Is.True,
                    "Cancellation should be a gRPC error, not a cancelled response task."
                );
                var error = Assert.Throws<RpcException>(() => response.GetAwaiter().GetResult());
                Assert.That(error.StatusCode, Is.EqualTo(StatusCode.Cancelled));
                Assert.That(executed, Is.EqualTo(!cancelReply));
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [TestCase(1)]
        [TestCase(3)]
        public void StartServer_OccupiedPortCleansUpAndAllowsRetry(int attempts)
        {
            var go = new GameObject("GrpcOccupiedPort");
            var server = go.AddComponent<GrpcTrainingServer>();
            var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Server.ExclusiveAddressUse = true;
            try
            {
                listener.Start();
                var port = ((IPEndPoint)listener.LocalEndpoint).Port;
                var environment = new RecordingEnvironment(1, 1);
                for (var attempt = 0; attempt < attempts; attempt++)
                {
                    LogAssert.Expect(
                        LogType.Error,
                        new Regex($"GrpcTrainingServer: Could not start on 127\\.0\\.0\\.1:{port}:")
                    );
                    Assert.Throws<IOException>(() => server.StartServer(environment, port));
                    Assert.That(server.IsRunning, Is.False);
                    Assert.That(server.BoundPort, Is.Zero);
                    Assert.That(server.LastConnectionError, Does.Contain($"127.0.0.1:{port}"));
                    Assert.That(server.RegisteredEnvironments, Is.Empty);
                    Assert.That(
                        typeof(GrpcTrainingServer)
                            .GetField(
                                "m_GrpcServer",
                                BindingFlags.Instance | BindingFlags.NonPublic
                            )
                            .GetValue(server),
                        Is.Null
                    );
                    Assert.That(
                        typeof(GrpcTrainingServer)
                            .GetField("m_Session", BindingFlags.Instance | BindingFlags.NonPublic)
                            .GetValue(server),
                        Is.Null
                    );
                    Assert.That(QueuedRequests(server), Is.Zero);
                }
                // The failed server must neither steal nor close someone else's socket.
                Assert.That(listener.Server.IsBound, Is.True);
                listener.Stop();
                server.StartServer(environment, port);
                Assert.That(server.IsRunning, Is.True);
                Assert.That(server.BoundPort, Is.EqualTo(port));
                Assert.That(server.LastConnectionError, Is.Null);
                Exchange(
                    server,
                    connection =>
                        connection.StartGymConnectorAsync(
                            new global::Schola.GymConnectorStartRequest()
                        )
                );
                var definition = Exchange(
                    server,
                    connection =>
                        connection.RequestTrainingDefinitionAsync(
                            new global::Schola.TrainingDefinitionRequest()
                        )
                );
                Assert.That(definition.EnvironmentDefinitions, Has.Count.EqualTo(1));
            }
            finally
            {
                listener.Stop();
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        sealed class RecordingEnvironment : IScholaEnvironment
        {
            public readonly int AgentCount;
            public readonly float Goal;
            public float Position;
            public int Steps,
                Resets;
            public int? LastSeed;
            public IReadOnlyDictionary<string, string> LastOptions;

            public RecordingEnvironment(int count, float goal)
            {
                AgentCount = count;
                Goal = goal;
            }

            public IReadOnlyDictionary<string, InteractionDefinition> Initialize()
            {
                var result = new Dictionary<string, InteractionDefinition>();
                for (var i = 0; i < AgentCount; i++)
                    result["agent_" + i] = new InteractionDefinition(
                        new BoxSpace { Dimensions = { new BoxSpaceDimension() } },
                        new BoxSpace { Dimensions = { new BoxSpaceDimension(-1, 1) } }
                    );
                return result;
            }

            public void Seed(int seed) => LastSeed = seed;

            public void SetOptions(IReadOnlyDictionary<string, string> options) =>
                LastOptions = options;

            public IReadOnlyDictionary<string, InitialAgentState> Reset()
            {
                Resets++;
                Position = 0;
                var result = new Dictionary<string, InitialAgentState>();
                for (var i = 0; i < AgentCount; i++)
                    result["agent_" + i] = new InitialAgentState
                    {
                        Observations = new BoxPoint { Values = { 0 } },
                    };
                return result;
            }

            public IReadOnlyDictionary<string, AgentState> Step(
                IReadOnlyDictionary<string, Point> actions
            )
            {
                Steps++;
                Position += ((BoxPoint)actions["agent_0"]).Values[0];
                var result = new Dictionary<string, AgentState>();
                foreach (var id in actions.Keys)
                    result[id] = new AgentState
                    {
                        Observations = new BoxPoint { Values = { Position } },
                        Reward = Position,
                        Terminated = Position >= Goal,
                    };
                return result;
            }
        }

        static global::Schola.StateUpdate BatchStep(
            int count,
            int agents,
            bool skipFirst = false,
            float secondAction = .25f
        )
        {
            var update = new global::Schola.StateUpdate
            {
                Status = global::Schola.CommunicatorStatus.Good,
                Step = new global::Schola.Step(),
            };
            for (var env = 0; env < count; env++)
            {
                var entry = new global::Schola.EnvironmentStep();
                if (!(skipFirst && env == 0))
                    for (var agent = 0; agent < agents; agent++)
                    {
                        var point = new global::Schola.Point
                        {
                            BoxPoint = new global::Schola.BoxPoint(),
                        };
                        point.BoxPoint.Values.Add(env == 1 ? secondAction : .25f);
                        point.BoxPoint.Shape.Add(1);
                        entry.Updates["agent_" + agent] = point;
                    }
                update.Step.Environments.Add(entry);
            }
            return update;
        }

        [TestCase(1, 1, 0)]
        [TestCase(1, 1, 1)]
        [TestCase(1, 1, 2)]
        [TestCase(1, 2, 0)]
        [TestCase(1, 2, 1)]
        [TestCase(1, 2, 2)]
        [TestCase(2, 1, 0)]
        [TestCase(2, 1, 1)]
        [TestCase(2, 1, 2)]
        [TestCase(2, 2, 0)]
        [TestCase(2, 2, 1)]
        [TestCase(2, 2, 2)]
        public void GymService_RoutesOrderedEnvironmentsAgentsAndIndependentResets(
            int count,
            int agents,
            int mode
        )
        {
            var go = new GameObject("GrpcBatch");
            var server = go.AddComponent<GrpcTrainingServer>();
            var environments = new RecordingEnvironment[count];
            for (var i = 0; i < count; i++)
                environments[i] = new RecordingEnvironment(agents, i == 0 ? .5f : 1);
            try
            {
                server.StartServer(environments, 0);
                Assert.That(server.RegisteredEnvironments, Has.Count.EqualTo(count));
                Assert.Throws<InvalidOperationException>(() =>
                    server.SetEnvironments(Array.Empty<ScholaEnvironmentComponent>())
                );
                Exchange(
                    server,
                    client =>
                        client.StartGymConnectorAsync(
                            new global::Schola.GymConnectorStartRequest
                            {
                                AutoresetType = (global::Schola.AutoResetType)mode,
                            }
                        )
                );
                var definition = Exchange(
                    server,
                    client =>
                        client.RequestTrainingDefinitionAsync(
                            new global::Schola.TrainingDefinitionRequest()
                        )
                );
                Assert.That(definition.EnvironmentDefinitions, Has.Count.EqualTo(count));
                foreach (var environment in definition.EnvironmentDefinitions)
                    Assert.That(environment.AgentDefinitions, Has.Count.EqualTo(agents));
                var reset = new global::Schola.StateUpdate { Reset = new global::Schola.Reset() };
                for (var i = 0; i < count; i++)
                {
                    var settings = new global::Schola.EnvironmentSettings { Seed = 17 + i };
                    settings.Options["level"] = i.ToString();
                    reset.Reset.Environments[i] = settings;
                }
                var initial = Exchange(server, client => client.UpdateStateAsync(reset));
                Assert.That(initial.InitialState.EnvironmentStates, Has.Count.EqualTo(count));
                for (var i = 0; i < count; i++)
                {
                    Assert.That(environments[i].LastSeed, Is.EqualTo(17 + i));
                    Assert.That(environments[i].LastOptions["level"], Is.EqualTo(i.ToString()));
                }
                Exchange(server, client => client.UpdateStateAsync(BatchStep(count, agents)));
                var final = Exchange(
                    server,
                    client => client.UpdateStateAsync(BatchStep(count, agents))
                );
                Assert.That(
                    final.TrainingState.EnvironmentStates[0].AgentStates["agent_0"].Terminated,
                    Is.True
                );
                Assert.That(final.InitialState != null, Is.EqualTo(mode == 0));
                if (mode == 0)
                    Assert.That(
                        final.InitialState.EnvironmentStates.Keys,
                        Is.EquivalentTo(new[] { 0 })
                    );
                if (count == 1 && mode == 2)
                {
                    TrainingLogAssert.ExpectException();
                    Assert.Throws<RpcException>(() =>
                        Exchange(
                            server,
                            client => client.UpdateStateAsync(BatchStep(count, agents, true))
                        )
                    );
                }
                else
                {
                    var next = Exchange(
                        server,
                        client => client.UpdateStateAsync(BatchStep(count, agents, mode != 0))
                    );
                    Assert.That(environments[0].Resets, Is.EqualTo(mode == 2 ? 1 : 2));
                    if (count == 2)
                    {
                        Assert.That(environments[1].Resets, Is.EqualTo(1));
                        Assert.That(
                            next.TrainingState.EnvironmentStates[1].AgentStates["agent_0"].Reward,
                            Is.EqualTo(.75f)
                        );
                    }
                }
                var allDefault = Exchange(
                    server,
                    client =>
                        client.UpdateStateAsync(
                            new global::Schola.StateUpdate { Reset = new global::Schola.Reset() }
                        )
                );
                Assert.That(allDefault.InitialState.EnvironmentStates, Has.Count.EqualTo(count));
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void GymService_RejectsInvalidBatchBeforeSteppingAnyEnvironment()
        {
            var go = new GameObject("GrpcBatchValidation");
            var server = go.AddComponent<GrpcTrainingServer>();
            var a = new RecordingEnvironment(1, 1);
            var b = new RecordingEnvironment(1, 1);
            try
            {
                Assert.Throws<ArgumentException>(() =>
                    server.StartServer(new IScholaEnvironment[] { a, a }, 0)
                );
                Assert.Throws<ArgumentException>(() =>
                    server.StartServer(new IScholaEnvironment[] { a, null }, 0)
                );
                server.StartServer(new[] { a, b }, 0);
                Exchange(
                    server,
                    client =>
                        client.StartGymConnectorAsync(new global::Schola.GymConnectorStartRequest())
                );
                Exchange(
                    server,
                    client =>
                        client.UpdateStateAsync(
                            new global::Schola.StateUpdate { Reset = new global::Schola.Reset() }
                        )
                );
                var unknown = new global::Schola.StateUpdate { Reset = new global::Schola.Reset() };
                unknown.Reset.Environments[2] = new global::Schola.EnvironmentSettings();
                Assert.Throws<RpcException>(() =>
                    Exchange(server, client => client.UpdateStateAsync(unknown))
                );
                Assert.That(a.Resets, Is.EqualTo(1));
                Assert.That(b.Resets, Is.EqualTo(1));
                Assert.Throws<RpcException>(() =>
                    Exchange(server, client => client.UpdateStateAsync(BatchStep(1, 1)))
                );
                TrainingLogAssert.ExpectException();
                Assert.Throws<RpcException>(() =>
                    Exchange(
                        server,
                        client => client.UpdateStateAsync(BatchStep(2, 1, secondAction: 2))
                    )
                );
                Assert.That(a.Steps, Is.Zero);
                Assert.That(b.Steps, Is.Zero);
                TrainingLogAssert.ExpectException();
                Assert.Throws<RpcException>(() =>
                    Exchange(server, client => client.UpdateStateAsync(BatchStep(2, 1)))
                );
                Exchange(
                    server,
                    client =>
                        client.UpdateStateAsync(
                            new global::Schola.StateUpdate { Reset = new global::Schola.Reset() }
                        )
                );
                Exchange(server, client => client.UpdateStateAsync(BatchStep(2, 1)));
                Assert.That(a.Steps, Is.EqualTo(1));
                Assert.That(b.Steps, Is.EqualTo(1));
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartServer_UsesOrderedInspectorListBeforeTheSingleEnvironmentFallback()
        {
            var root = new GameObject("GrpcOrderedList");
            var server = root.AddComponent<GrpcTrainingServer>();
            try
            {
                var environments = new MultiAgentEnvironment[2];
                for (var i = 0; i < 2; i++)
                {
                    var go = new GameObject("Environment " + i);
                    go.transform.SetParent(root.transform);
                    var environment = go.AddComponent<MultiAgentEnvironment>();
                    environment.SetAgents(
                        new[]
                        {
                            new KeyValuePair<string, ScholaAgent>(
                                "env_" + i,
                                AddTranslateAgent(go, "Agent", "position")
                            ),
                        }
                    );
                    environments[i] = environment;
                }
                var ordered = new[] { environments[1], environments[0] };
                server.SetEnvironments(ordered);
                ordered[0] = null;
                Assert.Throws<ArgumentException>(() =>
                    server.SetEnvironments(new[] { environments[0], environments[0] })
                );
                // This legacy field has no agents. The list must take priority over it.
                SetSerializedField(
                    server,
                    "m_Environment",
                    root.AddComponent<SingleAgentEnvironment>()
                );
                SetSerializedField(server, "m_Port", 0);
                server.StartServer();
                Assert.That(server.RegisteredEnvironments[0], Is.SameAs(environments[1]));
                Assert.That(server.RegisteredEnvironments[1], Is.SameAs(environments[0]));
                Exchange(
                    server,
                    client =>
                        client.StartGymConnectorAsync(new global::Schola.GymConnectorStartRequest())
                );
                var definition = Exchange(
                    server,
                    client =>
                        client.RequestTrainingDefinitionAsync(
                            new global::Schola.TrainingDefinitionRequest()
                        )
                );
                Assert.That(
                    definition.EnvironmentDefinitions[0].AgentDefinitions.Keys,
                    Is.EquivalentTo(new[] { "env_1" })
                );
                Assert.That(
                    definition.EnvironmentDefinitions[1].AgentDefinitions.Keys,
                    Is.EquivalentTo(new[] { "env_0" })
                );
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(root);
            }
        }

        [Test]
        public void ResolvePort_FallsBackWhenFlagMissing()
        {
            Assert.That(GrpcTrainingServer.ResolvePort(8000), Is.EqualTo(8000));
        }

        [Test]
        public void MaxRequestsPerFrame_ClampsBelowOneToOne()
        {
            var go = new GameObject("GrpcMaxRequests");
            try
            {
                var server = go.AddComponent<GrpcTrainingServer>();
                server.MaxRequestsPerFrame = 0;
                Assert.That(server.MaxRequestsPerFrame, Is.EqualTo(1));
                server.MaxRequestsPerFrame = 8;
                Assert.That(server.MaxRequestsPerFrame, Is.EqualTo(8));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void PumpRequests_WithLimit_ProcessesMultipleQueuedRpcs()
        {
            var go = new GameObject("GrpcBatchPump");
            var server = go.AddComponent<GrpcTrainingServer>();
            Channel channel = null;
            try
            {
                server.StartServer(new RecordingEnvironment(1, 1), 0);
                channel = new Channel("127.0.0.1", server.BoundPort, ChannelCredentials.Insecure);
                var client = new global::Schola.GymService.GymServiceClient(channel);
                using var call1 = client.StartGymConnectorAsync(
                    new global::Schola.GymConnectorStartRequest(),
                    deadline: DateTime.UtcNow.AddSeconds(10)
                );
                using var call2 = client.StartGymConnectorAsync(
                    new global::Schola.GymConnectorStartRequest(),
                    deadline: DateTime.UtcNow.AddSeconds(10)
                );
                Assert.That(
                    SpinWait.SpinUntil(() => QueuedRequests(server) == 2, 5000),
                    Is.True,
                    "Both RPCs did not reach Unity's request queue."
                );

                var processed = server.PumpRequests(2);

                Assert.That(processed, Is.EqualTo(2));
                Assert.That(call1.ResponseAsync.Wait(5000), Is.True);
                Assert.That(call2.ResponseAsync.Wait(5000), Is.True);
            }
            finally
            {
                server.StopServer();
                channel?.ShutdownAsync().Wait(1000);
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        static string DefinitionIds(GrpcTrainingServer server)
        {
            Exchange(
                server,
                client =>
                    client.StartGymConnectorAsync(new global::Schola.GymConnectorStartRequest())
            );
            var definition = Exchange(
                server,
                client =>
                    client.RequestTrainingDefinitionAsync(
                        new global::Schola.TrainingDefinitionRequest()
                    )
            );
            Assert.That(definition.EnvironmentDefinitions, Has.Count.EqualTo(1));
            var ids = new List<string>(definition.EnvironmentDefinitions[0].AgentDefinitions.Keys);
            ids.Sort(StringComparer.Ordinal);
            return string.Join(",", ids);
        }

        [Test]
        public void StartServer_WithoutAnEnvironment_Throws()
        {
            var go = new GameObject("GrpcNoEnvironment");
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                Assert.Throws<InvalidOperationException>(() => server.StartServer());
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartServer_BothEnvironmentViewsOnGameObject_Throws()
        {
            var go = new GameObject("GrpcBothViews");
            var agent = AddTranslateAgent(go, "Agent", "position");
            go.AddComponent<SingleAgentEnvironment>().SetAgent(agent);
            LogAssert.Expect(
                LogType.Error,
                new Regex(
                    $"{nameof(SingleAgentEnvironment)} and {nameof(MultiAgentEnvironment)} cannot both be"
                )
            );
            go.AddComponent<MultiAgentEnvironment>()
                .SetAgents(new[] { new KeyValuePair<string, ScholaAgent>("agent", agent) });
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                Assert.That(
                    () => server.StartServer(),
                    Throws.InvalidOperationException.With.Message.Contains(
                        "more than one environment view"
                    )
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartServer_UnassignedUsesTheEnvironmentAndAgentsOnItsGameObject()
        {
            var go = new GameObject("GrpcResolveOwn");
            var agent = AddTranslateAgent(go, "Agent", "position");
            go.AddComponent<SingleAgentEnvironment>().SetAgent(agent);
            var server = go.AddComponent<GrpcTrainingServer>();
            SetSerializedField(server, "m_Port", 0);
            try
            {
                try
                {
                    server.StartServer();
                }
                catch (DllNotFoundException error)
                {
                    Assert.Fail("Native grpc_csharp_ext failed to load: " + error.Message);
                }
                catch (TypeInitializationException error)
                    when (error.InnerException is DllNotFoundException)
                {
                    Assert.Fail(
                        "Native grpc_csharp_ext failed to load: " + error.InnerException.Message
                    );
                }

                Assert.That(DefinitionIds(server), Is.EqualTo(SingleAgentAdapter.DefaultAgentId));
                var serializedEnv = typeof(GrpcTrainingServer)
                    .GetField("m_Environment", BindingFlags.Instance | BindingFlags.NonPublic)
                    .GetValue(server);
                Assert.That(serializedEnv, Is.Null);
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartServer_UsesAssignedEnvironmentBeforeTheOneOnItsGameObject()
        {
            var go = new GameObject("GrpcResolveAssigned");
            var other = new GameObject("GrpcAssignedEnvironment");
            go.AddComponent<MultiAgentEnvironment>()
                .SetAgents(
                    new[]
                    {
                        new KeyValuePair<string, ScholaAgent>(
                            "own",
                            AddTranslateAgent(go, "Own", "position")
                        ),
                    }
                );
            var assigned = other.AddComponent<MultiAgentEnvironment>();
            assigned.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>(
                        "assigned",
                        AddTranslateAgent(other, "Assigned", "position")
                    ),
                }
            );
            var server = go.AddComponent<GrpcTrainingServer>();
            SetSerializedField(server, "m_Environment", assigned);
            SetSerializedField(server, "m_Port", 0);
            try
            {
                try
                {
                    server.StartServer();
                }
                catch (DllNotFoundException error)
                {
                    Assert.Fail("Native grpc_csharp_ext failed to load: " + error.Message);
                }
                catch (TypeInitializationException error)
                    when (error.InnerException is DllNotFoundException)
                {
                    Assert.Fail(
                        "Native grpc_csharp_ext failed to load: " + error.InnerException.Message
                    );
                }

                Assert.That(DefinitionIds(server), Is.EqualTo("assigned"));
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(other);
            }
        }

        [Test]
        public void StartServer_ServesMultiAgentEnvironmentOverGymService()
        {
            var go = new GameObject("GrpcMultiAgentDefinition");
            var agentA = AddTranslateAgent(go, "A", "position");
            var agentB = AddTranslateAgent(go, "B", "position");
            var environment = go.AddComponent<MultiAgentEnvironment>();
            environment.SetAgents(
                new[]
                {
                    new KeyValuePair<string, ScholaAgent>("agent_0", agentA),
                    new KeyValuePair<string, ScholaAgent>("agent_1", agentB),
                }
            );
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                try
                {
                    server.StartServer(environment.AsTrainingEnvironment(), 0);
                }
                catch (DllNotFoundException error)
                {
                    Assert.Fail("Native grpc_csharp_ext failed to load: " + error.Message);
                }
                catch (TypeInitializationException error)
                    when (error.InnerException is DllNotFoundException)
                {
                    Assert.Fail(
                        "Native grpc_csharp_ext failed to load: " + error.InnerException.Message
                    );
                }

                Assert.That(DefinitionIds(server), Is.EqualTo("agent_0,agent_1"));
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void StartStop_DefinitionResetAndStep_OverLoopbackGymService()
        {
            var go = new GameObject("GrpcLoopback");
            var agent = AddTranslateAgent(go, "Agent", "position");
            var environment = go.AddComponent<SingleAgentEnvironment>();
            environment.SetAgent(agent);
            var server = go.AddComponent<GrpcTrainingServer>();
            try
            {
                try
                {
                    server.StartServer(environment.AsTrainingEnvironment(), 0);
                }
                // Every supported Editor architecture ships a native library, so a load
                // failure is a packaging bug rather than a reason to skip.
                catch (DllNotFoundException error)
                {
                    Assert.Fail("Native grpc_csharp_ext failed to load: " + error.Message);
                }
                catch (TypeInitializationException error)
                    when (error.InnerException is DllNotFoundException)
                {
                    Assert.Fail(
                        "Native grpc_csharp_ext failed to load: " + error.InnerException.Message
                    );
                }

                Assert.That(server.IsRunning, Is.True);
                Assert.That(server.BoundPort, Is.GreaterThan(0));

                Exchange(
                    server,
                    client =>
                        client.StartGymConnectorAsync(new global::Schola.GymConnectorStartRequest())
                );

                var definition = Exchange(
                    server,
                    client =>
                        client.RequestTrainingDefinitionAsync(
                            new global::Schola.TrainingDefinitionRequest()
                        )
                );
                Assert.That(definition.EnvironmentDefinitions, Has.Count.EqualTo(1));
                Assert.That(
                    definition
                        .EnvironmentDefinitions[0]
                        .AgentDefinitions.ContainsKey("SingleAgent"),
                    Is.True
                );

                var resetState = Exchange(
                    server,
                    client =>
                    {
                        var update = new global::Schola.StateUpdate
                        {
                            Status = global::Schola.CommunicatorStatus.Good,
                            Reset = new global::Schola.Reset(),
                        };
                        update.Reset.Environments[0] = new global::Schola.EnvironmentSettings();
                        return client.UpdateStateAsync(update);
                    }
                );
                Assert.That(resetState.InitialState, Is.Not.Null);
                Assert.That(
                    resetState
                        .InitialState.EnvironmentStates[0]
                        .AgentStates.ContainsKey("SingleAgent"),
                    Is.True
                );

                var stepState = Exchange(
                    server,
                    client =>
                    {
                        var translate = new global::Schola.Point
                        {
                            BoxPoint = new global::Schola.BoxPoint(),
                        };
                        translate.BoxPoint.Values.AddRange(new[] { 0.1f, 0f, 0f });
                        translate.BoxPoint.Shape.Add(3);
                        var action = new global::Schola.Point
                        {
                            DictPoint = new global::Schola.DictPoint(),
                        };
                        action.DictPoint.Values["translate"] = translate;
                        var step = new global::Schola.Step();
                        var envStep = new global::Schola.EnvironmentStep();
                        envStep.Updates["SingleAgent"] = action;
                        step.Environments.Add(envStep);
                        return client.UpdateStateAsync(
                            new global::Schola.StateUpdate
                            {
                                Status = global::Schola.CommunicatorStatus.Good,
                                Step = step,
                            }
                        );
                    }
                );
                Assert.That(stepState.TrainingState, Is.Not.Null);
                Assert.That(
                    stepState
                        .TrainingState.EnvironmentStates[0]
                        .AgentStates.ContainsKey("SingleAgent"),
                    Is.True
                );

                Exchange(
                    server,
                    client =>
                        client.UpdateStateAsync(
                            new global::Schola.StateUpdate
                            {
                                Status = global::Schola.CommunicatorStatus.Closed,
                            }
                        )
                );

                server.StopServer();
                Assert.That(server.IsRunning, Is.False);
            }
            finally
            {
                server.StopServer();
                UnityEngine.Object.DestroyImmediate(go);
            }
        }
    }
}
