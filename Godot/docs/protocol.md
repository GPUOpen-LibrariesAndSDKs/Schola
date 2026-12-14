# Training protocol

Godot talks to Schola's Python trainers over gRPC with the same `GymService` contract as Unreal Schola. The protocol is defined once, in the repository-level [`Proto/`](../../Proto) directory, and shared by both engines and the Python package; Godot does not keep its own copy. This page describes how the Godot side serves it. For setup and the connector's properties, see [Train with Python](../README.md#train-with-python).

Python is the client and drives every call. Godot is the server: it listens on `127.0.0.1:<port>` and answers one call at a time.

## Components

```mermaid
flowchart LR
    PY["Schola Python client<br/>(GymEnv, SB3 / RLlib wrappers)"]
    subgraph GD["Godot training scene"]
        GC["GrpcConnector<br/>gRPC server, worker threads"]
        LOOP["ConnectorLoop<br/>main thread, one update per physics frame"]
        HB["HostTrainingBackend"]
        HOST["ScholaTrainingHost<br/>(internal child)"]
        ENV["ScholaEnvironment / ScholaAgent nodes"]
    end
    PY <-- "GymService over gRPC" --> GC
    GC -- "queued calls" --> LOOP
    LOOP --> HB --> HOST --> ENV
```

| Component                    | Role                                                                                                                                                | Code                                                                               |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `ScholaTrainingConnector`    | The node you add to a training scene. Owns one session at a time and creates a fresh `ScholaTrainingHost` for each one.                             | `Godot/src/training/bindings/schola_training_connector.*`                          |
| `GrpcConnector`              | Implements `GymService`. Receives Python's calls on gRPC threads and hands them to the main thread; never touches Godot itself.                     | `Godot/src/transport/grpc/grpc_connector.*`                                        |
| Message conversion           | Converts between protobuf and core types: spaces, points, definitions, states, and errors.                                                          | `Godot/src/transport/grpc/space_conversion.*`, `training_messages.*`               |
| `Connector`, `ConnectorLoop` | Engine-independent session logic: enforces Python's call order and runs each call on a `TrainingBackend`. Tested with a fake connector and backend. | `Godot/src/core/connector/connector.*`, `Godot/tests/unit/connector_loop_test.cpp` |
| `HostTrainingBackend`        | Adapts the runtime's `ScholaTrainingHost` to the core `TrainingBackend` interface.                                                                  | `Godot/src/training/bindings/host_training_backend.*`                              |

The training extension only reaches the runtime through bound Godot methods, so an exported game can leave out `addons/schola_training/` entirely.

### Connector interface and tests

`Connector` (`Godot/src/core/connector/connector.h`) is Python's side of a session with the protocol removed: `open`, `wait_for_start`, `reply_start`, `publish_definition`, `wait_for_update`, `reply_reset`, `reply_step`, `fail` and `close`. `ConnectorLoop` drives it in the Python client's order and runs each update on a `TrainingBackend`. `GrpcConnector` is the only production implementation, so changing the transport would not change the session logic.

The unit tests in `Godot/tests/unit/connector_loop_test.cpp` run `ConnectorLoop` without Python or Godot, using two stand-ins under `Godot/tests/unit/support/`: `FakeConnector` takes the place of `GrpcConnector`, and `FakeTrainingBackend` takes the place of the host reached through `HostTrainingBackend`. The transport tests under `Godot/tests/transport/` cover `GrpcConnector` itself against a real gRPC client.

## Session

```mermaid
sequenceDiagram
    participant P as Python
    participant G as Godot
    Note over G: first physics frame: listen on 127.0.0.1:port
    P->>G: StartGymConnector {autoreset_type}
    G-->>P: GymConnectorStartResponse
    P->>G: RequestTrainingDefinition
    G-->>P: TrainingDefinition {spaces per environment and agent}
    P->>G: UpdateState {reset: seeds and options}
    G-->>P: State {initial observations}
    loop once per physics frame
        P->>G: UpdateState {step: actions}
        G-->>P: State {observations, rewards, terminated, truncated}
    end
    P->>G: UpdateState {status: CLOSED}
    G-->>P: State {}
    Note over G: keep the port and wait for the next session
```

| Python call                         | What Godot does                                                                                                                                                                                                             |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `StartGymConnector`                 | Accepts any of the protocol's auto-reset modes: `SAME_STEP` (the default), `NEXT_STEP` or `DISABLED`.                                                                                                                       |
| `RequestTrainingDefinition`         | Returns every environment's agents with their observation and action spaces. The definition is fixed for the session; later requests get the same answer.                                                                   |
| `UpdateState` with `reset`          | Resets the named environments with their seeds and options and returns their initial observations.                                                                                                                          |
| `UpdateState` with `step`           | Applies one action per unfinished agent, advances one physics frame, and returns each agent's observation, reward, `terminated` and `truncated`. Under `SAME_STEP`, environments that finished are reset in the same reply. |
| `UpdateState` with `status: CLOSED` | Ends the session normally.                                                                                                                                                                                                  |

Each physics frame blocks until Python's next update, so an action and its reward always land on the same frame. The game does not respond while it waits.

When Python closes a session normally, the connector keeps the port and waits for another session, as Unreal Schola does. `schola rllib train` relies on this: it connects once to read the definition and again to train. Each session gets a fresh `ScholaTrainingHost` with the same agent IDs and spaces.

## Identifiers and data

- **Environments** are numbered from 0 in depth-first scene-tree order. `Reset` is keyed by that index and `Step` lists environments in that order.
- **Agents** are keyed by their resolved agent ID: `ScholaAgent.agent_id`, or the node name if it is empty. IDs must be unique within an environment.
- **Spaces and points** support Box, Discrete, MultiDiscrete, MultiBinary and Dict. Text spaces and points are rejected as incompatible.

## Errors

A failed call reaches Python as a gRPC error whose message starts with the call's name. Godot then ends the session and rejects any later call in it.

| Godot status                          | gRPC code             | Typical cause                                                                                         |
| ------------------------------------- | --------------------- | ----------------------------------------------------------------------------------------------------- |
| `INVALID_ARGUMENT`, `INVALID_DATA`    | `INVALID_ARGUMENT`    | Unknown environment or agent, an action outside its space, malformed data                             |
| `NOT_FOUND`                           | `NOT_FOUND`           | The scene has no `ScholaEnvironment`, or an action names an agent that is not part of its environment |
| `FAILED_PRECONDITION`, `INCOMPATIBLE` | `FAILED_PRECONDITION` | A call out of order, such as `UpdateState` before `StartGymConnector`, or an unsupported space type   |
| `TIMEOUT`                             | `DEADLINE_EXCEEDED`   | Python did not connect within `start_timeout_sec`, or sent no update within `step_timeout_sec`        |
| `CLOSED`                              | `UNAVAILABLE`         | Godot closed the session, or Python disconnected                                                      |
| `RUNTIME_FAILURE`                     | `INTERNAL`            | The game failed to reset or step, or the port could not be opened                                     |

If the port is already in use, the connector reports which address failed and suggests `-ScholaPort=<n>`.

## Session states

`ScholaTrainingConnector.is_training()` is true while a session runs. The node emits `session_closed()` each time Python closes a session normally, and `training_finished(error: String)` once when training ends: with an empty string on a normal finish, or with the reason, which is also pushed as an error.

```mermaid
stateDiagram-v2
    [*] --> listening: first physics frame
    listening --> training: Python starts a session
    training --> listening: Python closes normally (session_closed)
    listening --> finished: no new session within start_timeout_sec
    training --> finished: error, timeout, or disconnect
    finished --> [*]: training_finished
```

When the first session is never started, the timeout is reported as an error. After at least one normal session, not starting another ends training normally.
