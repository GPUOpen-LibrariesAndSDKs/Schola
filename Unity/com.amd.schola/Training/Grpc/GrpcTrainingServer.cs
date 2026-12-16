// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;
using UnityEngine;

namespace AMD.Schola.Training
{
    /// <summary>
    /// Hosts Schola's <c>GymService</c> in-process, the way Unreal's <c>URPCGymConnector</c>
    /// does. Trainers connect with <c>GrpcProtocol(..., credential_mode="insecure")</c>.
    /// </summary>
    /// <remarks>
    /// Default port is 8000. Pass <c>-ScholaPort=</c> on the Unity command line to override,
    /// matching Unreal. gRPC callbacks only enqueue work; environment ops run in
    /// <see cref="Update"/> / <see cref="PumpRequests"/> on the main thread.
    /// Serves an ordered list of <see cref="ScholaEnvironmentComponent"/> views
    /// (<see cref="SingleAgentEnvironment"/> or <see cref="MultiAgentEnvironment"/>). With no
    /// list, uses the assigned environment or the one on this GameObject when none is assigned.
    /// Native Grpc.Core plugins are Editor-only in v1.
    /// </remarks>
    [DisallowMultipleComponent]
    [DefaultExecutionOrder(100)]
    [AddComponentMenu("Schola/gRPC Training Server")]
    public sealed class GrpcTrainingServer : MonoBehaviour
    {
        [SerializeField]
        ScholaEnvironmentComponent m_Environment;

        [
            SerializeField,
            Tooltip(
                "Ordered environments on this connection. Leave empty to use Environment or the local Single/Multi Agent Environment."
            )
        ]
        ScholaEnvironmentComponent[] m_Environments = Array.Empty<ScholaEnvironmentComponent>();

        IReadOnlyList<IScholaEnvironment> m_RegisteredEnvironments =
            Array.Empty<IScholaEnvironment>();

        [SerializeField]
        int m_Port = 8000;

        [SerializeField]
        int m_RequestTimeoutSeconds = 30;

        [SerializeField, Tooltip("Dedicated training owns the 3D physics clock until stopped.")]
        bool m_DedicatedPhysics;

        [SerializeField, Min(0.001f)]
        float m_PhysicsDeltaTime = 0.02f;

        [SerializeField, Range(1, 100)]
        int m_PhysicsSubsteps = 1;
        public bool DedicatedPhysics
        {
            get => m_DedicatedPhysics;
            set
            {
                if (m_Running)
                    throw new InvalidOperationException(
                        "Stop training before changing physics mode."
                    );
                m_DedicatedPhysics = value;
            }
        }
        public float PhysicsDeltaTime
        {
            get => m_PhysicsDeltaTime;
            set => m_PhysicsDeltaTime = value;
        }
        public int PhysicsSubsteps
        {
            get => m_PhysicsSubsteps;
            set => m_PhysicsSubsteps = value;
        }

        [
            SerializeField,
            Min(1),
            Tooltip(
                "Maximum gRPC requests processed per Update frame. Increase for faster synchronous Transform-only training."
            )
        ]
        int m_MaxRequestsPerFrame = 1;

        [SerializeField]
        bool m_RunScriptOnPlay;

        [SerializeField]
        TrainingScriptSettings m_ScriptSettings = new TrainingScriptSettings();

        LaunchableScript m_Script;
        Server m_GrpcServer;
        Task m_ShutdownTask;
        TrainingBatchSession m_Session;
        readonly ConcurrentQueue<Pending> m_Requests = new ConcurrentQueue<Pending>();
        readonly object m_RequestLock = new object();
        volatile bool m_Running;
        bool m_HasStarted;
        int m_TimeoutMilliseconds;

        sealed class Pending
        {
            public Func<object> Work;
            public int State; // 0 queued, 1 executing, 2 cancelled
            public readonly TaskCompletionSource<object> Reply = new TaskCompletionSource<object>(
                TaskCreationOptions.RunContinuationsAsynchronously
            );
        }

        public bool IsRunning => m_Running;
        public int BoundPort { get; private set; }
        public string LastConnectionError { get; private set; }
        internal TrainingBatchSession Session => m_Session;

        /// <summary>Environment ids are their indices in this immutable running snapshot.</summary>
        public IReadOnlyList<IScholaEnvironment> RegisteredEnvironments => m_RegisteredEnvironments;

        /// <summary>Configure the Inspector list before starting the server.</summary>
        public void SetEnvironments(IEnumerable<ScholaEnvironmentComponent> environments)
        {
            if (m_Running)
                throw new InvalidOperationException(
                    "Stop the server before changing environments."
                );
            if (environments == null)
                throw new ArgumentNullException(nameof(environments));
            var snapshot = environments.ToArray();
            ValidateEnvironments(ResolveTrainingEnvironments(snapshot));
            m_Environments = snapshot;
        }

        static IScholaEnvironment[] ResolveTrainingEnvironments(
            IReadOnlyList<ScholaEnvironmentComponent> environments
        )
        {
            if (environments == null || environments.Count == 0)
                throw new ArgumentException(
                    "Register at least one environment.",
                    nameof(environments)
                );
            var resolved = new IScholaEnvironment[environments.Count];
            for (var i = 0; i < environments.Count; i++)
            {
                var component = environments[i];
                if (component == null)
                    throw new ArgumentException(
                        "Registered environments cannot be null.",
                        nameof(environments)
                    );
                resolved[i] = component.AsTrainingEnvironment();
            }
            return resolved;
        }

        static IScholaEnvironment[] ValidateEnvironments(
            IReadOnlyList<IScholaEnvironment> environments
        )
        {
            if (environments == null || environments.Count == 0)
                throw new ArgumentException(
                    "Register at least one environment.",
                    nameof(environments)
                );
            var snapshot = new IScholaEnvironment[environments.Count];
            for (var i = 0; i < environments.Count; i++)
            {
                var environment = environments[i];
                if (
                    environment == null
                    || (environment is UnityEngine.Object component && component == null)
                )
                    throw new ArgumentException(
                        "Registered environments cannot be null.",
                        nameof(environments)
                    );
                for (var j = 0; j < i; j++)
                    if (ReferenceEquals(snapshot[j], environment))
                        throw new ArgumentException(
                            "An environment cannot be registered twice.",
                            nameof(environments)
                        );
                snapshot[i] = environment;
            }
            return snapshot;
        }

        public bool RunScriptOnPlay
        {
            get => m_RunScriptOnPlay;
            set => m_RunScriptOnPlay = value;
        }

        public int MaxRequestsPerFrame
        {
            get => Math.Max(1, m_MaxRequestsPerFrame);
            set => m_MaxRequestsPerFrame = Math.Max(1, value);
        }

        public TrainingScriptSettings ScriptSettings => m_ScriptSettings;

        public bool IsScriptRunning => m_Script != null && m_Script.IsRunning;

        void Start()
        {
            m_HasStarted = true;
            if (Application.isPlaying)
                StartServer();
        }

        void OnEnable()
        {
            if (m_HasStarted && Application.isPlaying)
                StartServer();
        }

        public void StartServer()
        {
            if (m_Running)
                return;
            if (m_Environments != null && m_Environments.Length > 0)
                StartServer(
                    ResolveTrainingEnvironments(m_Environments),
                    ResolvePort(m_Port),
                    m_RequestTimeoutSeconds
                );
            else
            {
                var environment = m_Environment;
                if (environment == null)
                {
                    var views = GetComponents<ScholaEnvironmentComponent>();
                    if (views.Length > 1)
                        throw new InvalidOperationException(
                            "This GameObject has more than one environment view "
                                + "(Single Agent Environment and Multi Agent Environment). "
                                + "Remove one, or assign Environment / Environments explicitly."
                        );
                    environment = views.Length == 1 ? views[0] : null;
                }
                if (environment == null)
                    throw new InvalidOperationException(
                        "Assign a Single Agent Environment or Multi Agent Environment to the gRPC training server."
                    );
                StartServer(
                    environment.AsTrainingEnvironment(),
                    ResolvePort(m_Port),
                    m_RequestTimeoutSeconds
                );
            }

            // Passing -ScholaDisableScript on the command line overrides the setting
            if (m_RunScriptOnPlay && !IsScriptDisabledOnCommandLine() && !IsScriptRunning)
            {
                m_Script = m_ScriptSettings.GetLaunchableScript(BoundPort, m_RequestTimeoutSeconds);
                if (!m_Script.LaunchScript())
                {
                    LastConnectionError =
                        "The training server is listening, but the trainer could not start. "
                        + m_Script.LastError
                        + " Check the Python executable and Schola environment, or connect a trainer manually.";
                    Debug.LogError(LastConnectionError, this);
                }
            }
        }

        public static bool IsScriptDisabledOnCommandLine()
        {
            foreach (var arg in Environment.GetCommandLineArgs())
            {
                if (string.Equals(arg, "-ScholaDisableScript", StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }

        /// <summary>Start on Unity's main thread. Port zero selects an available port for tests.</summary>
        public void StartServer(
            IScholaEnvironment environment,
            int port,
            int requestTimeoutSeconds = 30
        )
        {
            StartServer(new[] { environment }, port, requestTimeoutSeconds);
        }

        /// <summary>Start an ordered batch on Unity's main thread. All entries share one connection.</summary>
        public void StartServer(
            IReadOnlyList<IScholaEnvironment> environments,
            int port,
            int requestTimeoutSeconds = 30
        )
        {
            if (m_Running)
                return;
            if (m_ShutdownTask != null && !m_ShutdownTask.IsCompleted)
                throw new InvalidOperationException("The previous gRPC server is still stopping.");
            if (m_Script != null && m_Script.HasPendingCleanup)
            {
                m_Script.KillScript();
                if (m_Script.HasPendingCleanup)
                    throw new InvalidOperationException(
                        "The previous training script is still stopping. " + m_Script.LastError
                    );
            }
            ValidateEndpoint(port, requestTimeoutSeconds);
            if (!Application.runInBackground)
            {
                Debug.LogWarning(
                    "Run In Background is disabled. Training can hang or hit DEADLINE_EXCEEDED when the Editor loses focus. Enable it in Edit → Project Settings → Player.",
                    this
                );
            }
            if (
                m_DedicatedPhysics
                && (
                    !float.IsFinite(m_PhysicsDeltaTime)
                    || m_PhysicsDeltaTime <= 0
                    || m_PhysicsDeltaTime > 1
                    || m_PhysicsSubsteps < 1
                    || m_PhysicsSubsteps > 100
                )
            )
                throw new ArgumentOutOfRangeException(
                    nameof(PhysicsDeltaTime),
                    "Dedicated physics requires a tick duration in (0, 1] and 1–100 substeps."
                );
            var snapshot = ValidateEnvironments(environments);
            m_RegisteredEnvironments = Array.AsReadOnly(snapshot);
            Listen(
                new TrainingBatchSession(
                    snapshot,
                    m_DedicatedPhysics ? m_PhysicsDeltaTime : 0,
                    m_PhysicsSubsteps
                ),
                port,
                requestTimeoutSeconds
            );
        }

        static void ValidateEndpoint(int port, int requestTimeoutSeconds)
        {
            if (
                port < 0
                || port > 65535
                || requestTimeoutSeconds < 1
                || requestTimeoutSeconds > 3600
            )
                throw new ArgumentOutOfRangeException(
                    nameof(port),
                    "Invalid port or request timeout."
                );
        }

        /// <summary>Unreal-compatible <c>-ScholaPort=</c> override; otherwise <paramref name="fallback"/>.</summary>
        public static int ResolvePort(int fallback)
        {
            foreach (var arg in Environment.GetCommandLineArgs())
            {
                const string prefix = "-ScholaPort=";
                if (
                    arg != null
                    && arg.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
                    && int.TryParse(arg.Substring(prefix.Length), out var port)
                    && port >= 0
                    && port <= 65535
                )
                    return port;
            }
            return fallback;
        }

        void Listen(TrainingBatchSession session, int port, int requestTimeoutSeconds)
        {
            m_ShutdownTask = null;
            m_Session = session;
            m_TimeoutMilliseconds = requestTimeoutSeconds * 1000;
            BoundPort = 0;
            LastConnectionError = null;
            try
            {
                // Assign before configuring: even a partially configured server must
                // remain available to StopServer if adding a service or port fails.
                m_GrpcServer = new Server();
                m_GrpcServer.Services.Add(
                    global::Schola.GymService.BindService(new GymServiceImpl(this))
                );
                m_GrpcServer.Ports.Add(
                    new ServerPort("127.0.0.1", port, ServerCredentials.Insecure)
                );
                // RPC callbacks use the same lock to check readiness and enqueue.
                // Hold it until native startup and publication are both complete.
                lock (m_RequestLock)
                {
                    m_GrpcServer.Start();
                    // Port 0 lets the OS pick. Never publish a failed/invalid binding.
                    var boundPort = m_GrpcServer.Ports.Single().BoundPort;
                    if (boundPort <= 0)
                        throw new IOException("gRPC did not bind a valid listening port.");
                    BoundPort = boundPort;
                    m_Running = true;
                }
            }
            catch (Exception error)
            {
                StopServer();
                var cleanupError = LastConnectionError;
                m_Session = null;
                m_RegisteredEnvironments = Array.Empty<IScholaEnvironment>();
                LastConnectionError =
                    $"{nameof(GrpcTrainingServer)}: Could not start on 127.0.0.1:{port}: {StartupErrorMessage(error)}";
                if (cleanupError != null)
                    LastConnectionError += " Cleanup: " + cleanupError;
                Debug.LogError(LastConnectionError, this);
                // Preserve StartServer's existing exception contract for callers.
                throw;
            }
        }

        static string StartupErrorMessage(Exception error)
        {
            for (var cause = error; cause != null; cause = cause.InnerException)
            {
                if (
                    !(cause is DllNotFoundException)
                    && !(cause is BadImageFormatException)
                    && !(cause is EntryPointNotFoundException)
                )
                    continue;
                var message =
                    "The native gRPC plugin is missing or incompatible with this Editor. "
                    + "Reimport/reinstall the Schola package and restart Unity. ";
                if (
                    RuntimeInformation.IsOSPlatform(OSPlatform.OSX)
                    && RuntimeInformation.ProcessArchitecture == Architecture.Arm64
                )
                    message +=
                        "Native Apple Silicon requires Schola's universal macOS plugin; "
                        + "an older x64-only package requires the Intel Unity Editor under Rosetta. ";
                return message + "Native loader: " + cause.Message;
            }
            return error.GetBaseException().Message;
        }

        void Update() => PumpRequests(m_MaxRequestsPerFrame);

        public void PumpRequests() => PumpRequests(1);

        public int PumpRequests(int maxRequests)
        {
            var limit = Math.Max(1, maxRequests);
            var processed = 0;
            while (processed < limit && m_Running && m_Requests.TryDequeue(out var pending))
            {
                if (Interlocked.CompareExchange(ref pending.State, 1, 0) != 0)
                    continue;
                processed++;
                try
                {
                    pending.Reply.TrySetResult(pending.Work());
                }
                catch (Exception error)
                {
                    pending.Reply.TrySetException(error);
                }
            }

            return processed;
        }

        internal async Task<T> RunOnMainThread<T>(ServerCallContext context, Func<T> work)
        {
            var pending = new Pending { Work = () => work() };
            // Enqueue and shutdown must be mutually exclusive: a callback that arrives
            // after the queue is drained must not wait for an Update that will never run.
            lock (m_RequestLock)
            {
                if (!m_Running)
                    throw StoppedException();
                m_Requests.Enqueue(pending);
            }
            var timeoutMs = m_TimeoutMilliseconds;
            if (context != null && context.Deadline != DateTime.MaxValue)
            {
                var remaining = (int)(context.Deadline - DateTime.UtcNow).TotalMilliseconds;
                if (remaining > 0)
                    timeoutMs = Math.Min(timeoutMs, remaining);
            }
            try
            {
                return (T)await WaitFor(pending, timeoutMs).ConfigureAwait(false);
            }
            catch (Exception error)
            {
                // Await unwraps faulted tasks and exposes cancellation directly,
                // instead of accessing Result on a cancelled continuation task.
                throw MapException(error);
            }
        }

        static async Task<object> WaitFor(Pending pending, int timeoutMs)
        {
            var completed = await Task.WhenAny(
                    pending.Reply.Task,
                    Task.Delay(Math.Max(1, timeoutMs))
                )
                .ConfigureAwait(false);
            if (completed != pending.Reply.Task)
            {
                Interlocked.CompareExchange(ref pending.State, 2, 0);
                throw new RpcException(
                    new Status(StatusCode.DeadlineExceeded, "Unity did not process the request.")
                );
            }
            return await pending.Reply.Task.ConfigureAwait(false);
        }

        static Exception MapException(Exception error)
        {
            if (error is RpcException)
                return error;
            if (error is OperationCanceledException)
                return new RpcException(
                    new Status(StatusCode.Cancelled, "Unity training request cancelled.")
                );
            if (error is ArgumentException || error is InvalidOperationException)
                return new RpcException(new Status(StatusCode.InvalidArgument, error.Message));
            return new RpcException(
                new Status(StatusCode.FailedPrecondition, error?.Message ?? "Unity training error.")
            );
        }

        public void StopServer()
        {
            lock (m_RequestLock)
            {
                m_Running = false;
                while (m_Requests.TryDequeue(out var pending))
                {
                    Interlocked.CompareExchange(ref pending.State, 2, 0);
                    pending.Reply.TrySetException(StoppedException());
                }
            }
            m_Session?.Dispose();
            m_Script?.KillScript();
            if (m_Script != null && m_Script.HasPendingCleanup)
                LastConnectionError =
                    "Training script cleanup is incomplete. " + m_Script.LastError;
            else
                m_Script = null;
            try
            {
                if (m_GrpcServer != null)
                {
                    // Grpc.Core 2.46.6 rejects KillAsync after ShutdownAsync has begun.
                    // Cancel queued work first, then use its supported forced shutdown
                    // directly so remaining network calls cannot hold the port open.
                    m_ShutdownTask ??= m_GrpcServer.KillAsync();
                    if (!m_ShutdownTask.Wait(1000))
                        LastConnectionError = "Timed out stopping the gRPC training server.";
                }
            }
            catch (Exception error)
            {
                LastConnectionError = error.GetBaseException().Message;
            }
            // Keep an unfinished shutdown observable and prevent a premature restart.
            // OnDisable/OnDestroy may call this again; reuse the same shutdown task.
            if (m_ShutdownTask == null || m_ShutdownTask.IsCompleted)
            {
                m_GrpcServer = null;
                m_ShutdownTask = null;
            }
            BoundPort = 0;
        }

        static RpcException StoppedException() =>
            new RpcException(new Status(StatusCode.Cancelled, "Unity training server stopped."));

        void OnDisable() => StopServer();

        void OnDestroy() => StopServer();
    }
}
