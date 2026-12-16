# Train Unity agents through Schola

This guide connects Unity observations, actions, rewards and episode lifecycle
to the existing Schola Python environment adapters. Users configure their environment
and reward logic; the package supplies the communication layer.

Unity talks to trainers the same way Unreal does. The **gRPC Training Server**
(`GrpcTrainingServer`) hosts Schola's `GymService` inside the Editor, and Python
connects to it with the same `GrpcProtocol` client it uses for Unreal. There is
no Python adapter or second wire format in between.

```mermaid
sequenceDiagram
  participant Py as GrpcProtocol
  participant Srv as GrpcTrainingServer
  participant Main as UnityMainThread
  Py->>Srv: StartGymConnector
  Py->>Srv: RequestTrainingDefinition
  Py->>Srv: UpdateState_reset_or_step
  Srv->>Main: enqueue_one_request
  Main-->>Py: State
```

| | Unreal | Unity |
| --- | --- | --- |
| Hosts `GymService` | `URPCGymConnector` | `GrpcTrainingServer` |
| Default port | **8000** | **8000** |
| Port override | `-ScholaPort=` | `-ScholaPort=` |
| Python client | `GrpcProtocol(..., credential_mode="insecure")` | Same |
| Environment work | Game thread (`Tick`) | Main thread (`Update`) |

## Quick start

Use Unity **6000.3.24f1** and Python **3.10–3.12**. Install `com.amd.schola`
through Package Manager, then install the Python tools from this repository root:

```powershell
python -m pip install -e "./Resources/python[sb3]"
```

Import **Training Demo** in Package Manager. Select **Tools > Schola > Create
Training Demo Scene**, save the scene, and enter Play Mode. Enable **Run In
Background** in Player settings so the Editor continues processing requests when
another window has focus. In the installed Python environment, run:

```powershell
schola unity train --timesteps 10000 --checkpoint ckpt/unity_ppo --export-onnx
```

This connects to Unity's `GymService` on `127.0.0.1:8000`, trains PPO using
Schola's existing `VecEnv` and `VecMergeDictActionWrapper`, and saves
`ckpt/unity_ppo.zip`. The trainer rounds the requested number of timesteps up to
complete 128-step rollouts. Ctrl+C interrupts training; a checkpoint is saved on
normal completion. A checkpoint is an SB3 model, not a Unity inference asset.
Add `--export-onnx` to also write an ONNX model, and see [setup.md](setup.md#3-run-onnx-with-python-closed)
to run it in Unity.

The gRPC runtime (Grpc.Core 2.46.6) ships Editor plugins for Windows x64, Linux
x64 and macOS x64/ARM64. The universal macOS plugin supports native Apple Silicon
Unity. Restart the Editor after replacing native plugins. A missing or incompatible
library produces repair instructions; Intel Unity under Rosetta remains a fallback
for older x64-only packages. Player builds do not include a training server yet.

On macOS/Linux, use `python3 -m pip install -e "./Resources/python[sb3]"` in your
chosen environment. See [setup.md](setup.md) for virtual environment commands.

## Run training on Play

Like Unreal's **Run Script On Play** on the gRPC Gym Connector, the **gRPC
Training Server** can launch the trainer itself, so no terminal is needed.

1. Select the object with the **gRPC Training Server** and tick **Run Script On Play**.
2. Under **Python Env Settings**, choose the Python that has Schola installed:
   **System PATH Python Env**, **Conda Env** (enter the env name), or **Custom
   Python Path** (for example `C:/path/to/repo/.venv/Scripts/python.exe`).
3. Leave **Python Script** on **Builtin Schola Unity Training Script** and set
   **Timesteps**, **Seed**, **Checkpoint Path** and **Export Final Model To Onnx**.
   Set **Onnx Path** to, for example, `Assets/Models/cube.onnx` to save the model
   inside the project. Relative paths start from the Unity project folder.
4. Enter Play Mode. The Console shows the launch command and the training output,
   prefixed with `[Schola script]`. Stopping Play Mode terminates the owned script
   and its connected descendants, including nested Conda/wrapper processes.

Choose **Custom Training Script** to run your own Python file, or set **Script Type**
to **Other** to launch any executable. Their **Args** are passed as `--Name Value`
and **Flags** as `--Flag`. Every script also receives `--port` (the bound
`GymService` port) and `--timeout`. Pass `-ScholaDisableScript` on the command
line to skip the launch without changing the setting.

**System PATH Python Env** selects `python` on Windows and `python3` on macOS/Linux.
Conda keeps its environment-local `python`; **Custom Python Path** uses the exact
interpreter you select (for example `/absolute/path/.venv/bin/python` on Unix).
The Editor's PATH may differ from a terminal's PATH. If automatic launch fails,
the Console/server status explains the problem and the healthy server stays
available for a manually launched trainer.

Unix cleanup snapshots the connected process tree before stopping parents,
terminates descendants first, and uses bounded waits followed by forced termination
if needed. An incomplete stop remains tracked and blocks launching a replacement
trainer until cleanup succeeds. It does not supervise deliberately detached daemons
or recover children after force-killing Unity. Stopping training is not a checkpoint
save guarantee; let normal completion save/export before stopping Play Mode.

## Connect an existing scene

1. Configure each `ScholaAgent` with sensors and actuators.

### Single-agent scene

2. Add **Schola > Single Agent Environment** and assign the agent in
   **Agent** (or leave **Agent** empty to auto-collect a lone active
   `ScholaAgent` under its GameObject).
   Training resolves this view through `AsTrainingEnvironment()`, which always
   wires the agent as **`SingleAgent`** (`SingleAgentAdapter.DefaultAgentId`),
   matching Unreal's single-agent adapter. Provide one or more `IReward` and
   `IEpisodeStatus` components on the agent (or under that agent); multiple
   enabled `IReward` hooks are summed and multiple enabled `IEpisodeStatus`
   hooks are combined with logical OR. They may sit anywhere under the
   environment, including its own GameObject. Without them rewards remain zero
   and that agent never finishes, and Unity logs a warning at startup. One
   component may implement both, and it is reset once per episode.
3. Add **Schola > gRPC Training Server** to the environment GameObject, or assign
   its **Environment** field explicitly. Default Port is **8000**.
4. For PPO with `TranslateActuator`, set **Max Displacement** above zero, e.g.
   **0.1**. This publishes and enforces per-axis finite bounds. Zero retains the
   existing unbounded action behavior, which the PPO convenience command rejects.
5. Disable any deterministic sample controller or inference stepper that also
   controls these agents. Enable Run In Background and enter Play Mode.
6. Run `schola unity train --port 8000`. Optionally set `--seed`, `--timesteps`,
   `--checkpoint`, `--timeout` (seconds to wait for Unity to accept the
   connection), `--export-onnx` and `--onnx-path`.

For several agents in one episode, use a **Multi Agent Environment** instead
(see [Multi-agent training](#multi-agent-training)).

Scene changes happen only on Unity's main thread. Each network step calls the
environment's synchronous `Step` exactly once, applying live agents' actions
and immediately collecting reward, status and observations. By default **it does
not advance Unity physics**, which suits Transform-based environments. For
Rigidbody actuators, tick **Dedicated Physics** on the gRPC Training Server so
each step simulates a fixed physics interval before reward and observation
collection (see [sensors-and-actuators.md](sensors-and-actuators.md#dedicated-training-session)).

## Use the existing Python training tools

Keep Unity in Play Mode and connect any existing Schola wrapper to the gRPC
Training Server, exactly as you would to a running Unreal instance, using an
`ExternalSimulator` (Unity is already running):

```python
from schola.core.protocols.protobuf.grpc_protocol import GrpcProtocol
from schola.core.simulators.external_simulator import ExternalSimulator
from schola.sb3.env import VecEnv
from schola.sb3.utils import VecMergeDictActionWrapper

env = VecMergeDictActionWrapper(VecEnv(
    ExternalSimulator(),
    GrpcProtocol("127.0.0.1", port=8000, credential_mode="insecure"),
))
try:
    observations = env.reset()
    # Pass env to SB3 PPO, or call env.step with batches of compatible actions.
finally:
    env.close()
```

Unity serves the shared `.proto` messages from `Proto/` using C# bindings
generated into `Training/Generated/`. `GymServiceImpl` maps each RPC onto
`TrainingBatchSession`, which routes each registered environment to its own
`TrainingSession` on the main thread.

## Scope and lifecycle

- One or more environments per endpoint. Assign **Environments** on the gRPC
  Training Server in a fixed order: the first is ID **0**, then **1**, and so on.
  Each entry is a separate `ScholaEnvironmentComponent`
  (`SingleAgentEnvironment` or `MultiAgentEnvironment`) with its own agent
  hierarchy and episode state. The server resolves each view through
  `AsTrainingEnvironment()` before stepping. Stop training before changing this
  list. An empty list keeps existing scenes working: the **Environment** field,
  or the component on the server's GameObject, serves as environment **0**.
  A **Single Agent Environment** always exposes one training id:
  **SingleAgent**. A **Multi Agent Environment** keys agents by string id; a
  blank id uses the agent's GameObject name only (it never emits
  **SingleAgent**). Agent ids need only be unique inside their own environment.
  Provide one step entry per registered environment. A reset resets every
  registered environment; omitted per-environment settings use defaults. Unknown
  reset ids are rejected. The server validates every environment's actions before
  any environment steps. These environments advance sequentially on the main
  thread, not in parallel.
- Supported values/spaces: **Dict**, **Box** with FLOAT32, **Discrete**, **MultiDiscrete**, and
  **MultiBinary**. Unsupported types, mismatched action keys/shapes/lengths,
  NaN/infinity, and actions outside declared bounds fail the RPC with a gRPC
  error status before the environment is stepped.
- Startup initializes sensors/actuators and snapshots reset poses once. A reset
  is required before the first step and after an operation fails. A new
  `StartGymConnector` (for example after the trainer reconnects) preserves the
  original snapshot while requiring a fresh reset.
- The environment is complete only when **every** agent has reported terminated
  or truncated. Until then a finished agent may be omitted from the action map.
  `TrainingSession` then leaves it unstepped and reports its terminal state
  again. If an action is sent for that agent, it is stepped again. Matches
  Unreal's gym connector.
- **SAME_STEP** (SB3 default): when every agent is done, return final states and
  separate reset observations for every agent in the same response.
  **NEXT_STEP**: the next step ignores its actions and returns the reset state
  for every agent with zero reward and cleared flags. Each environment completes
  and auto-resets independently. **DISABLED**: a completed environment in a batch
  stays frozen and repeats its final state while other environments continue;
  an explicit reset starts all environments again. The single-environment path
  retains its existing behavior of rejecting further steps until explicit reset.
- Reset seeds/options are forwarded to `Seed`/`SetOptions` (options only when
  the request has some). Built-in environments dispatch them to any enabled
  `ISeedable` / `IEnvironmentOptions` components and `OnSeed` / `OnSetOptions`
  subclass overrides (logging a one-time warning if nothing handles them). The
  Python seed still configures PPO.
  SB3 exposes one slot per agent, but resets belong to environments. The sync
  and async SB3 adapters use each environment's first agent-slot seed for that
  shared reset. Per-slot options must match in Python values and types within an
  environment; conflicting options fail before any environment resets. With
  two agents per environment, `env.seed(7)` supplies environment seeds `7`, `9`,
  and so on. Pending seeds/options are consumed after a successful reset.
  Both adapters validate option-list lengths and element types in `set_options`
  before replacing any pending settings. `None` means no options, including in
  a list entry. Values retain their Python types until the protocol serializes
  them; integer `1` and string `"1"` are different shared reset options.
- `GrpcTrainingServer` pumps up to **Max Requests Per Frame** (default `1`)
  queued RPCs per `Update`. Increase it for faster synchronous Transform-only
  training.
- The server binds to loopback with insecure credentials, like Unreal. One
  trainer owns an endpoint at a time. If Unity does not process a request within
  the component's **Request Timeout Seconds**, the RPC fails with
  `DEADLINE_EXCEEDED`; start/reset to resume. Stopping Play Mode shuts the server
  down after completing queued requests with `CANCELLED` errors. The pinned
  Grpc.Core runtime uses a single forced shutdown call; repeated stop calls are
  safe, and an unfinished shutdown prevents a premature restart. A trainer may
  see `UNAVAILABLE` if the connection closes before its cancellation status arrives.
  If a listening port is already occupied, startup logs the address and cause,
  records `LastConnectionError`, and cleans up the failed server. Release the
  port or choose another **Port**, then retry. No gRPC thread reads or mutates Unity scene
  state.

## Multiple environments on one connection

1. Create a separate GameObject with a **Single Agent Environment** or
   **Multi Agent Environment** for each episode.
   Put each environment's agents and hooks under its own root. Separate the
   roots spatially so their scenes do not overlap.
2. Add one **Schola > gRPC Training Server** and populate its **Environments**
   list in the desired order. This list takes priority over **Environment**.
3. Enter Play Mode and run the usual `schola unity train --port 8000` command.
   For SB3, all agents across the connection must share compatible spaces, and
   agents within each environment must finish together. Different environments
   can finish on different steps. Two environments with two agents each produce
   four SB3 slots. This batches training environments; policy inference batching
   is a separate feature.

Code can start custom `IScholaEnvironment` implementations with
`server.StartServer(environments, port)`; the server snapshots their order and
rejects null or duplicate entries. Existing single-environment overloads remain.

## Multi-agent training

1. Add **Schola > Multi Agent Environment** and put each `ScholaAgent` under its
   GameObject, or list them in **Agents** with a stable string id each, or call
   `AddAgent` / `SetAgent` / `SetAgents` from code. With an empty list, every
   active `ScholaAgent` under the GameObject is collected (stopping at nested
   environments). A blank id always resolves to that agent's GameObject name;
   this path never uses **SingleAgent**. Put `IReward` and `IEpisodeStatus` on
   each agent (or under that agent, skipping nested agents)—multiple enabled
   hooks on an agent are summed (`IReward`) or OR'd (`IEpisodeStatus`)—or attach
   environment-level `IAgentReward` and `IAgentEpisodeStatus` components on the
   environment root to score/terminate agents by `agentId`. Parameterless
   `IReward`/`IEpisodeStatus` hooks on the environment's own GameObject are
   ignored once there are several agents. An agent with no episode status never
   finishes, so the environment never ends.
2. Add **Schola > gRPC Training Server** to the same GameObject, or assign its
   **Environment** field.
3. For `schola unity train` (SB3), every agent must share the same observation
   and action spaces, and every agent must finish an episode on the same step.
   The command trains one shared policy; each agent is one vectorized slot, so
   one 128-step rollout collects 128 steps per agent. Use
   **Tools > Schola > Create Multi-Agent Training Demo Scene** for a ready
   example.
4. When agents differ or finish at different times, train with RLlib's `RayEnv`
   connected to Unity's port with
   `GrpcProtocol("127.0.0.1", 8000, credential_mode="insecure")`. RLlib keeps
   true multi-agent dicts and stops sending actions for finished agents.
   To share an RLlib policy, give slots with identical observation and action
   spaces the same **Agent Type** in the Multi Agent Environment Inspector.
   A blank **Agent Type** uses the agent ID as its policy ID.

## Verification

Run Unity EditMode tests, including assembly `AMD.Schola.Tests.Training`, in Test
Runner. `GrpcTrainingServerTests` drives a real `GymService` client through
start, definition, reset, step and close (skipped where the native gRPC library
cannot load). Python wiring for `schola unity train` is covered by
`Test/unity/test_train_grpc.py` and `Test/unity/test_train_export.py`. The
optional live tests exercise the real Unity gRPC server with Schola's existing
client, episode boundaries, PPO updates and checkpoint reload.

For a batch integration host, create a dedicated Unity project that installs this
package and lists `com.amd.schola` in the manifest's `testables`. Then run the
installed Editor with `-batchmode -nographics -projectPath <project>` and
`-executeMethod AMD.Schola.Tests.Training.TrainingIntegrationHost.Run`. Set
`SCHOLA_TEST_UNITY_PORT` to an unused port in both the Editor process and test
terminal. Set `SCHOLA_TEST_UNITY_AGENTS=2` on the Editor process for the
two-agent live tests (omit it for the single-agent suite). Set
`SCHOLA_TEST_UNITY_ENVS=2` in both processes for the vectorized tests. Once the Editor log
contains `SCHOLA_US4_READY:<port>`, run:

```powershell
python -m pytest Test/unity --confcutdir=Test/unity -n 0
```

Repeat with a freshly started host for each `(SCHOLA_TEST_UNITY_ENVS,
SCHOLA_TEST_UNITY_AGENTS)` combination: `(1,1)`, `(1,2)`, `(2,1)`, `(2,2)`.
Use matching variables in the Editor and Python terminal. `test_unity_live.py`
covers one environment; `test_vectorized_unity_live.py` covers two. Both connect
directly through `GrpcProtocol(..., credential_mode="insecure")`.
EditMode regressions also cover null/empty environment arrays, a real
`JsonUtility` round trip, per-environment seeds/options, all reset modes, and
rejection of an invalid second action before either environment moves.

The integration host uses real agent, sensor, actuator, environment and gRPC
training server components. It pumps requests through Editor updates rather than
Play Mode and stays alive until its dedicated process is terminated. Without the
port environment variable the live tests skip. This verifies the connection and a
short optimizer run; it does not measure task convergence or player/IL2CPP support.

Run EditMode tests in Unity Test Runner and `Test/unity` under pytest before
merging training changes. Live Editor numbers vary by host; treat CI
`unity-tests` and `python` jobs as the source of truth.

## Physics actuators and camera observations

See [Modular sensors, actuators, and visual training](sensors-and-actuators.md) for component setup, dedicated physics ownership, SB3 teleport compatibility, and visual PPO training/export.
