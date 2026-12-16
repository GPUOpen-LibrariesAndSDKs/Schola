# Unity Training

This folder contains the Unity-side training connection. `GrpcTrainingServer`
hosts Schola's `GymService` in-process and dispatches requests to
`TrainingBatchSession` on Unity's main thread. It owns one `TrainingSession` per
registered environment. The Inspector holds `ScholaEnvironmentComponent` views
(`SingleAgentEnvironment` or `MultiAgentEnvironment`); each session speaks the
`IScholaEnvironment` from `AsTrainingEnvironment()`.

Unity follows Unreal's communication strategy: the engine hosts Schola's
`GymService` in-process and Python connects with `GrpcProtocol`.

- `Grpc/GrpcTrainingServer.cs` is the component (Unreal: `URPCGymConnector`). It
  listens on `127.0.0.1` with insecure credentials, default port **8000**,
  overridden by `-ScholaPort=` exactly as in Unreal. It serializes
  `ScholaEnvironmentComponent` views and resolves each through
  `AsTrainingEnvironment()` before stepping. A **Single Agent Environment**
  wires **`SingleAgent`** via `SingleAgentAdapter.DefaultAgentId`; a **Multi
  Agent Environment** implements `IScholaEnvironment` directly. gRPC threads only
  enqueue work; `Update` runs up to `MaxRequestsPerFrame` (default `1`) queued
  requests per frame on the main thread.
- `Grpc/GymServiceImpl.cs` implements `StartGymConnector`,
  `RequestTrainingDefinition` and `UpdateState`, mapping protobuf onto
  `TrainingBatchSession` through `ProtoTrainingMapper`, preserving ordered
  environment ids and per-environment reset observations.
- `TrainingBatchSession.cs` validates a whole batch before stepping, routes
  independent episode lifecycles, and requires a full reset after a failed step.
  The **Environments** Inspector list defines ids in registration order; an empty
  list retains the assigned/local single-environment fallback.
- `TrainingSession.cs` drives `IScholaEnvironment` and implements
  reset modes, episode completion and action validation. `TrainingWire.cs` holds
  the in-memory request/response types and space/point conversions it uses.
- `Generated/` holds C# bindings for `Proto/`; `../Plugins/Grpc/` holds the
  Grpc.Core runtime.

Enter Play Mode on a scene with the component, then:

```bash
schola unity train --port 8000 --timesteps 128 --checkpoint ckpt/grpc_smoke
```

**Run Script On Play** launches the same command with the bound port. The gRPC
assemblies are Editor-only for now, so player builds have no training server.
The native plugin runs on Windows x64, Linux x64 and macOS (Intel and Apple
Silicon), as described in [`Plugins/Grpc/README.md`](../Plugins/Grpc/README.md).
See [the training guide](../Documentation~/training.md).

## Optional direct-gRPC code generation tooling

From the repository root, run:

```sh
python .github/scripts/generate_csharp.py
python .github/scripts/generate_csharp.py --check
```

The generator downloads the checksum-verified **Grpc.Tools 2.67.0** NuGet package
and uses its bundled `protoc` and `grpc_csharp_plugin` to generate messages and
both client/server service bindings from every `Proto/**/*.proto`. It requires
Python 3.11 and network access, without Unity or .NET. Supported hosts are Linux
x64/arm64, Windows x64, and macOS x64 (Apple Silicon requires Rosetta 2).

Output belongs in `Unity/com.amd.schola/Training/Generated/`. This directory is
reserved for generated C#; regeneration removes stale `.cs` files, preserves
existing `.meta` files, and leaves `Proto/` and the Python/C++ outputs untouched.
Import the generated folder in Unity to create metadata, remove metadata for
deleted sources, and commit the `.cs` and `.meta` files together. The generated
code compiles against the Google.Protobuf and Grpc.Core runtime in
`../Plugins/Grpc/`; the generator does not install them.

The generated baseline is committed, so `codegen-check.yml` runs `--check` on
every PR that touches `Proto/` or `Training/Generated/`. It generates into a
temporary directory and fails for changed, missing, or stale C# files, with a
diff and the regeneration command. `.meta` files are checked separately by
`checks.yml`. CI checks Git history so deleting even the entire baseline fails.
`--check` itself always fails when the baseline is missing. For isolated local
generation or comparison, use `--output /path/to/directory`.

## Player smoke-test contract (future player gRPC support)

The reserved player smoke-test CI expects to start a player with:

```text
SmokeTest.x86_64 -batchmode -nographics -ScholaPort=50051 -logFile ...
```

See `.github/workflows/smoke-test.yml` (`SMOKE_PORT` / `run` job) and
`.github/scripts/unity_smoke_test.py`. `GrpcTrainingServer` already parses
`-ScholaPort=` (same spelling and `=` form as Unreal's
`FParse::Value(..., TEXT("ScholaPort="), Port)` in
`Source/ScholaProtobuf/Private/GymConnectors/gRPC/gRPCGymConnector.cpp`), falls
back to its **Port** field, and serves the `GymService` the smoke script connects
to with `GrpcProtocol(..., credential_mode="insecure")` and `ExternalSimulator`.
What remains is shipping the gRPC assemblies and native plugins in players.

**Do not commit `Unity/SmokeTestProject` until:**

1. The gRPC assemblies and native plugins load in a player build and the smoke
   script passes against it locally, and
2. `.github/scripts/check_meta_files.py` skips project `ProjectSettings/` and
   `Packages/` (see the AGENT TODO in that file). Otherwise `checks.yml` fails.

Once both are done and the smoke-test project exists, the `build` and `run` jobs
in `smoke-test.yml` turn on with no workflow edits.
