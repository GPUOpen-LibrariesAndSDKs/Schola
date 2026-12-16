# AMD Schola Unity — architecture overview (UML)

Simplified view of the Unity package: Runtime agents and environments, the Python↔Unity gRPC training connection, and local inference.

**Training path (Unreal parity):** Unity hosts Schola's `GymService` in-process through `GrpcTrainingServer` (`Training/Grpc/`, `Training/Generated/`, `Plugins/Grpc/`; loopback, insecure credentials, default port 8000, `-ScholaPort=` override). Python connects with the same `GrpcProtocol` it uses for Unreal. States return in the RPC responses. There is no Python bridge or TCP training server.

---

## 1. Layered architecture

**Takeaway:** Runtime owns Observe/Act and episodes. Training reaches Runtime through Unity's in-process gRPC `GymService`, `TrainingBatchSession` and per-environment `TrainingSession`s. Inference reuses the same agent loop without rewards, reset, or Python.

```mermaid
classDiagram
  direction TB

  %% —— Python Integration ——
  class VecEnv {
    <<Python SB3>>
    one slot per agent
    ordered env indices
  }
  class GrpcProtocol {
    <<Python>>
    GymServiceStub
  }

  %% —— Unity Training US4 ——
  class GrpcTrainingServer {
    loopback :8000 insecure
    +StartServer()
    +PumpRequests()
    +StopServer()
    +RunScriptOnPlay bool
  }
  class GymServiceImpl {
    StartGymConnector
    RequestTrainingDefinition
    UpdateState
  }
  class TrainingBatchSession {
    +Handle(TrainingRequest) TrainingResponse
  }
  class TrainingSession {
    +Handle(TrainingRequest) TrainingResponse
  }
  class TrainingWire {
    <<static>>
    +EncodeSpace / EncodePoint
    +DecodePoint / Validate
  }
  class TrainingScriptSettings {
    +GetLaunchableScript(port, timeout)
  }
  class LaunchableScript {
    +LaunchScript()
    +KillScript()
  }

  %% —— Unity Runtime US1–US3 ——
  class ScholaEnvironmentComponent {
    <<abstract>>
    +AsTrainingEnvironment() IScholaEnvironment
  }
  class SingleAgentEnvironment {
    +SetAgent(ScholaAgent)
  }
  class SingleAgentAdapter {
    +DefaultAgentId SingleAgent
  }
  class MultiAgentEnvironment {
    +SetAgent(id ScholaAgent)
    +SetAgents(map)
  }
  class IScholaEnvironment {
    <<interface>>
    +Initialize() map~string InteractionDefinition~
    +Reset() map~string InitialAgentState~
    +Step(map) map~string AgentState~
  }
  class IAgent {
    <<interface>>
    +Define() Space
    +DefineActionSpace() Space
    +Observe() Point
    +Act(Point)
  }
  class ScholaAgent {
    +Sensors IReadOnlyList~ISensor~
    +Actuators IReadOnlyList~IActuator~
    +Define() Space
    +DefineActionSpace() Space
    +Observe() Point
    +Act(Point)
  }
  class ISensor {
    <<interface>>
    +ObservationKey string
    +GetObservationSpace() Space
    +CollectObservations() Point
  }
  class PositionSensor
  class IActuator {
    <<interface>>
    +ActionKey string
    +GetActionSpace() Space
    +ValidateAction(Point)
    +TakeAction(Point)
  }
  class TranslateActuator
  class IReward {
    <<interface>>
    <<placeholder>>
    +ComputeReward() float
  }
  class IEpisodeStatus {
    <<interface>>
    <<placeholder>>
    +GetStatus(out terminated out truncated)
  }
  class AgentState {
    +Observations Point
    +Reward float
    +Terminated bool
    +Truncated bool
  }
  class IPolicy {
    <<interface>>
    +Init(InteractionDefinition) bool
    +Think(Point observations, out Point actions) bool
  }
  class IStepper {
    <<interface>>
    +Init(agents, policy) bool
    +Step() bool
  }
  class SimpleStepper

  %% —— Unity Inference (PolicyRunner ships in the Training Demo sample) ——
  class PolicyRunner {
    +FramesPerStep int
    +IsRunning bool
    +StartRunning()
    +StopRunning()
  }
  class SentisPolicy {
    +Init(InteractionDefinition) bool
    +Think(observations, out actions) bool
  }

  %% Relationships
  VecEnv --> GrpcProtocol
  GrpcProtocol ..> GymServiceImpl : gRPC GymService

  GrpcTrainingServer *-- GymServiceImpl
  GymServiceImpl ..> GrpcTrainingServer : RunOnMainThread
  GymServiceImpl --> TrainingBatchSession
  TrainingBatchSession "1" *-- "1..*" TrainingSession : registration order
  GrpcTrainingServer ..> TrainingScriptSettings : Run Script On Play
  TrainingScriptSettings ..> LaunchableScript
  TrainingSession ..> TrainingWire
  TrainingSession --> IScholaEnvironment
  GrpcTrainingServer ..> ScholaEnvironmentComponent : serializes views

  ScholaEnvironmentComponent <|-- SingleAgentEnvironment
  ScholaEnvironmentComponent <|-- MultiAgentEnvironment
  SingleAgentEnvironment --> SingleAgentAdapter : AsTrainingEnvironment
  SingleAgentAdapter ..|> IScholaEnvironment
  MultiAgentEnvironment ..|> IScholaEnvironment
  MultiAgentEnvironment "1" *-- "*" ScholaAgent : by agent id
  SingleAgentEnvironment "1" --> "1" ScholaAgent
  MultiAgentEnvironment ..> IReward : optional
  MultiAgentEnvironment ..> IEpisodeStatus : optional
  SingleAgentAdapter ..> AgentState : Step
  MultiAgentEnvironment ..> AgentState : Step

  ScholaAgent ..|> IAgent
  PositionSensor ..|> ISensor
  TranslateActuator ..|> IActuator
  ScholaAgent "1" o-- "*" ISensor
  ScholaAgent "1" o-- "*" IActuator

  SimpleStepper ..|> IStepper
  SentisPolicy ..|> IPolicy
  PolicyRunner --> SentisPolicy
  PolicyRunner --> SimpleStepper : Step every N frames
  SimpleStepper --> IPolicy
  SimpleStepper --> IAgent
```

**Cardinality:** One or more `ScholaEnvironmentComponent` views per server (ordered indices). **Single Agent Environment** always trains under `"SingleAgent"` via `SingleAgentAdapter`. **Multi Agent Environment** keys agents by id (blank id → GameObject name only). Python `GymEnv` stays one agent per env; `schola unity train` uses SB3 `VecEnv` and can train many agents on one env (shared policy).

**Sensor/actuator lists:** `ScholaAgent` holds any MonoBehaviour that implements `ISensor` / `IActuator`, so a custom sensor or actuator needs no agent change. `PositionSensor` and `TranslateActuator` are the built-in ones. The lists are saved as `MonoBehaviour` references because Unity cannot serialize interface fields. A component in the wrong list throws a clear error.

**Shared loop:** Training and inference both call `IAgent.Observe` / `IAgent.Act`. Only training uses environment reward, terminated/truncated, reset, and the gRPC connection.

Sources: `Runtime/`, `Training/`, `Inference/`, `Proto/GymConnector.proto`, `Resources/python/schola/scripts/unity.py`.

---

## 2. Space / Point model

**Takeaway:** Spaces describe legal shapes; points carry values. Built-in sensors use Box leaves under Dict; Teleport can use MultiDiscrete actions. Discrete, MultiDiscrete and MultiBinary exist for nesting and training; `SentisPolicy` has no MultiBinary.

```mermaid
classDiagram
  direction TB

  class Space {
    <<abstract>>
  }
  class BoxSpace {
    +Dimensions
    +Shape
  }
  class DictSpace {
    +Spaces Dict~string Space~
  }
  class DiscreteSpace {
    +High int
  }
  class MultiDiscreteSpace {
    +List~int~ High
  }
  class MultiBinarySpace {
    +Shape int
  }

  class Point {
    <<abstract>>
  }
  class BoxPoint {
    +Values List~float~
  }
  class DictPoint {
    +Points Dict~string Point~
  }
  class DiscretePoint {
    +Value int
  }
  class MultiDiscretePoint {
    +List~int~ Values
  }
  class MultiBinaryPoint {
    +Values List~bool~
  }

  Space <|-- BoxSpace
  Space <|-- DictSpace
  Space <|-- DiscreteSpace
  Space <|-- MultiDiscreteSpace
  Space <|-- MultiBinarySpace
  DictSpace o-- Space

  Point <|-- BoxPoint
  Point <|-- DictPoint
  Point <|-- DiscretePoint
  Point <|-- MultiDiscretePoint
  Point <|-- MultiBinaryPoint
  DictPoint o-- Point
```

Session node kinds: `"dict"` | `"box"` | `"discrete"` | `"multi_discrete"` | `"multi_binary"`, mapped to and from proto by `ProtoTrainingMapper`. MultiDiscrete is supported through training, native Teleport, and Sentis integer outputs; proto `Text` is unimplemented in Unity.

Sources: `Runtime/Spaces/`, `Runtime/Points/`, `Training/TrainingWire.cs`, `Training/Grpc/ProtoTrainingMapper.cs`.

---

## 3. One training step (behavioral anchor)

```mermaid
sequenceDiagram
  participant Py as GrpcProtocol
  participant Impl as GymServiceImpl
  participant Srv as GrpcTrainingServer
  participant Ses as TrainingSession
  participant Env as IScholaEnvironment
  participant Ag as ScholaAgent

  Py->>Impl: UpdateState(step)
  Impl->>Srv: RunOnMainThread (queued)
  Srv->>Ses: via TrainingBatchSession in Update (one session per env)
  Ses->>Env: Step(actions for live agents)
  Env->>Ag: Act then Observe
  Env-->>Ses: AgentState map for those agents
  Ses->>Ses: add the saved terminal state of each finished agent
  Ses-->>Impl: TrainingResponse
  Impl-->>Py: State (training_state)
```

`TrainingBatchSession` validates the whole batch before stepping and gathers responses in registration order. Each `TrainingSession` may autoreset when every agent in its environment is done. Environments do not auto-reset inside `Step`.

---

## 4. Unity vs Unreal (parity notes)

Short comparison for partner discussions (no full Unreal UML here):

1. **Environments** — Authors pick **Single Agent Environment** (box API, `SetAgent`) or **Multi Agent Environment** (dictionary API). Training resolves views through `AsTrainingEnvironment()`: `SingleAgentAdapter` implements `IScholaEnvironment` with a fixed `"SingleAgent"` key; `MultiAgentEnvironment` implements `IScholaEnvironment` directly. This mirrors Unreal's view/adapter split. `GrpcTrainingServer` serializes `ScholaEnvironmentComponent` and resolves before stepping. The finished-agent rule that Unreal keeps in `TScholaEnvironment::Step` lives in `TrainingSession`.
2. **Agent surface** — Both `IAgent`s include `Define`. Unreal's also has status; Unity's is `Define` / `DefineActionSpace` / `Observe` / `Act` only.
3. **Reward / done** — Unreal fills reward and flags inside env `Step`; Unity splits them into optional `IReward` / `IEpisodeStatus` (no Runtime framework class; samples implement them).
4. **Connector** — Both engines host `GymService` in-process: Unreal through `URPCGymConnector`, Unity through `GrpcTrainingServer`. Same RPCs, default port 8000, `-ScholaPort=` override and Python client. Both serve multiple environments on one connection; Unity uses the ordered Environments list for ids.
5. **Run Script On Play** — Same idea on both sides (`URPCGymConnector` ↔ `GrpcTrainingServer` + `LaunchableScript`): launch the trainer on Play, stop when the session ends.

---

## Legend

| Marker | Meaning |
| --- | --- |
| Solid types | On `main` in Runtime, Training, Inference, or Python |
| `<<placeholder>>` | Contract with no Runtime framework class (`IReward`, `IEpisodeStatus`) |
| Dashed links | Optional binding or cross-process dependency |