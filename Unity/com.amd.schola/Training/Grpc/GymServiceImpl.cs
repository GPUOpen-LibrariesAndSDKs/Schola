// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

using System;
using System.Linq;
using System.Threading.Tasks;
using Grpc.Core;

namespace AMD.Schola.Training
{
    /// <summary>
    /// Schola <c>GymService</c> that forwards RPCs onto the Unity main thread via
    /// <see cref="GrpcTrainingServer"/>.
    /// </summary>
    sealed class GymServiceImpl : global::Schola.GymService.GymServiceBase
    {
        readonly GrpcTrainingServer m_Server;

        public GymServiceImpl(GrpcTrainingServer server)
        {
            m_Server = server ?? throw new ArgumentNullException(nameof(server));
        }

        public override Task<global::Schola.GymConnectorStartResponse> StartGymConnector(
            global::Schola.GymConnectorStartRequest request,
            ServerCallContext context
        )
        {
            return m_Server.RunOnMainThread(
                context,
                () =>
                {
                    var response = m_Server.Session.Handle(
                        new TrainingRequest
                        {
                            command = "start",
                            autoreset = (int)request.AutoresetType,
                        }
                    );
                    EnsureOk(response);
                    return new global::Schola.GymConnectorStartResponse();
                }
            );
        }

        public override Task<global::Schola.TrainingDefinition> RequestTrainingDefinition(
            global::Schola.TrainingDefinitionRequest request,
            ServerCallContext context
        )
        {
            return m_Server.RunOnMainThread(
                context,
                () =>
                {
                    var response = m_Server.Session.Handle(
                        new TrainingRequest { command = "definition" }
                    );
                    EnsureOk(response);
                    return ProtoTrainingMapper.ToTrainingDefinition(response);
                }
            );
        }

        public override Task<global::Schola.State> UpdateState(
            global::Schola.StateUpdate request,
            ServerCallContext context
        )
        {
            return m_Server.RunOnMainThread(
                context,
                () =>
                {
                    if (request.Status == global::Schola.CommunicatorStatus.Closed)
                    {
                        m_Server.Session.Handle(new TrainingRequest { command = "close" });
                        return new global::Schola.State();
                    }
                    if (request.Status != global::Schola.CommunicatorStatus.Good)
                        throw new RpcException(
                            new Status(
                                StatusCode.InvalidArgument,
                                "Unsupported communicator status"
                            )
                        );

                    switch (request.UpdateCase)
                    {
                        case global::Schola.StateUpdate.UpdateOneofCase.Reset:
                            return HandleReset(request.Reset);
                        case global::Schola.StateUpdate.UpdateOneofCase.Step:
                            return HandleStep(request.Step);
                        default:
                            throw new RpcException(
                                new Status(StatusCode.InvalidArgument, "Expected reset or step")
                            );
                    }
                }
            );
        }

        global::Schola.State HandleReset(global::Schola.Reset reset)
        {
            var count = m_Server.RegisteredEnvironments.Count;
            foreach (var envId in reset.Environments.Keys)
                if (envId < 0 || envId >= count)
                    throw new RpcException(
                        new Status(
                            StatusCode.InvalidArgument,
                            "Unknown Unity environment id: " + envId
                        )
                    );
            // An omitted settings entry means default seed/options, not a partial reset.
            var entries = new TrainingEnvironmentRequest[count];
            for (var i = 0; i < count; i++)
            {
                reset.Environments.TryGetValue(i, out var settings);
                entries[i] = new TrainingEnvironmentRequest
                {
                    id = i,
                    hasSeed = settings?.HasSeed ?? false,
                    seed = settings?.Seed ?? 0,
                    options = settings
                        ?.Options.Select(pair => new TrainingEntry
                        {
                            key = pair.Key,
                            value = pair.Value,
                        })
                        .ToArray(),
                };
            }
            var response = m_Server.Session.Handle(Request("reset", entries));
            EnsureOk(response);
            return ProtoTrainingMapper.ToInitialStateResponse(response);
        }

        global::Schola.State HandleStep(global::Schola.Step step)
        {
            if (step.Environments.Count != m_Server.RegisteredEnvironments.Count)
                throw new RpcException(
                    new Status(
                        StatusCode.InvalidArgument,
                        "Supply one step entry per registered environment."
                    )
                );
            // Decode every environment before executing any step. An empty action map is
            // valid for NEXT_STEP reset; the session validates actions for active episodes.
            var entries = step
                .Environments.Select(
                    (environment, index) =>
                        new TrainingEnvironmentRequest
                        {
                            id = index,
                            actions = environment
                                .Updates.OrderBy(pair => pair.Key, StringComparer.Ordinal)
                                .Select(pair => new TrainingAgentAction
                                {
                                    id = pair.Key,
                                    action = ProtoTrainingMapper.FromProtoPoint(pair.Value),
                                })
                                .ToArray(),
                        }
                )
                .ToArray();
            var response = m_Server.Session.Handle(Request("step", entries));
            EnsureOk(response);
            return ProtoTrainingMapper.ToTrainingState(response);
        }

        static TrainingRequest Request(string command, TrainingEnvironmentRequest[] entries)
        {
            if (entries.Length == 1)
            {
                var entry = entries[0];
                return new TrainingRequest
                {
                    command = command,
                    hasSeed = entry.hasSeed,
                    seed = entry.seed,
                    options = entry.options,
                    actions = entry.actions,
                };
            }
            return new TrainingRequest { command = command, environments = entries };
        }

        static void EnsureOk(TrainingResponse response)
        {
            if (response == null || !response.ok)
                throw new RpcException(
                    new Status(
                        StatusCode.FailedPrecondition,
                        response?.error ?? "Training request failed."
                    )
                );
        }
    }
}
