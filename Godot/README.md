# Schola for Godot

This directory contains the Godot port of AMD Schola. The design keeps reusable reinforcement-learning logic independent from Godot, gRPC, and ONNX so that each part can be developed and tested separately.

Repository workflow and contribution requirements are defined in [`CONTRIBUTING.md`](../CONTRIBUTING.md). Binding engineering rules are defined in the [`Godot development contract`](docs/development_contract.md). This guide contains the supported toolchain and executable development commands.

**New contributor?** Follow [Supported toolchain](#supported-toolchain) and [Build and run](#build-and-run), run the tests, open `Godot/project.godot`, and press F6 on the [RaceTrack inference scene](examples/race_track/README.md#quick-start-watch-the-trained-policy). Then read [Directory structure](#directory-structure), [Module boundaries](#module-boundaries), and the [codebase map](docs/maintenance.md) before your first change.

## Key features

- **Built from Godot nodes:** create agents and environments with `ScholaEnvironment` and `ScholaAgent`, and set them up in the Inspector or in code.
- **Ready-made sensors and actuators:** ray, camera, path and velocity sensors; movement, rotation, teleport and vehicle actuators.
- **Training with Python:** connect Stable-Baselines3 or RLlib to Godot over the same gRPC protocol and Python package as Unreal Schola, with one agent or many.
- **No Python in your game:** export the trained model to ONNX and run it in Godot with ONNX Runtime.
- **Editor tools:** Inspector warnings and a Schola dock catch setup problems early, and an episode monitor shows rewards and episode endings.

## Install the plugin in your Godot project

**Requires:** Godot 4.7.2.

1. Download `Schola-Godot-<platform>-<arch>.zip` from a [Schola release](https://github.com/GPUOpen-LibrariesAndSDKs/Schola/releases) that includes Godot packages, or download the `schola-plugin-<platform>-<arch>` artifact of a successful `main` run of [Godot CI](../.github/workflows/godot.yml). Packages exist for Windows x86_64, Linux x86_64 and macOS arm64, and each contains the runtime and editor tools.
2. Extract it and copy `addons/schola/` into your project's `addons/` folder.
3. Enable **AMD Schola** under **Project Settings > Plugins**.

**For training** (Windows x86_64, Linux x86_64 and macOS arm64, Python 3.12), also copy `addons/schola_training/` and install the Schola Python wheel from the same package, as described in [Train from a package](docs/distribution.md#train-from-a-package), or [build from source](#build-and-run). On macOS, clear the download quarantine as described in [macOS: Gatekeeper and quarantine](docs/distribution.md#macos-gatekeeper-and-quarantine).

## Core workflows

1. **Describe the task.** Add a `ScholaEnvironment` with child `ScholaAgent` nodes. Define observation and action spaces in the Inspector or [in code](#define-spaces-in-code), and implement `_reset_episode(seed, options)` and `_get_step_result(agent)` for rewards and episode endings.
2. **Add sensors and actuators.** Use the built-in sensors (ray, camera, path, velocity) and actuators (movement, rotation, teleport, vehicle), or write your own observation and action hooks. See [Reusable sensors and actuators](#reusable-sensors-and-actuators) and the [interactive component example](examples/components/README.md).
3. **Check your setup.** Inspector warnings and the Schola dock flag missing or mismatched setup, and the episode monitor shows rewards and episode endings while the scene runs. The [manual environment example](examples/manual_environment/README.md) tests reset, actions, and results without Python.
4. **Train with Python.** Add a `ScholaTrainingConnector` to the training scene, start Godot, and connect the trainer over localhost gRPC. Keep the connector in training scenes only. See [Train with Python](#train-with-python) for timeouts and reconnecting.
5. **Train several agents.** One environment can hold agents with different spaces, each ending its episode independently. Use RLlib for mixed agents; see the [two-agent example](examples/multi_agent/README.md).
6. **Run the policy in your game.** Export to ONNX, assign it to `ScholaOnnxPolicy`, and list the agents in `ScholaInferenceStepper`. See [Running a trained policy](#running-a-trained-policy).

The [RaceTrack example](examples/race_track/README.md) covers the full loop: train a car with Stable-Baselines3 PPO, export it to ONNX, and watch the committed policy drive without Python. For image observations, see the [camera example](examples/camera_target/README.md).

## Architecture

```mermaid
flowchart LR
    Python[Shared Schola Python trainers] <-->|Shared Proto contract / gRPC| Training[Training extension]
    Training --> Host[Runtime environment and lifecycle]
    Host --> Agents[Godot agents / sensors / actuators]
    Model[Exported ONNX policy] --> Inference[Runtime inference stepper]
    Inference --> Agents
    Editor[Inspector / dock / monitor] --> Host
```

- `src/core` holds the logic that does not depend on Godot, so it can be tested on its own.
- Godot bindings, gRPC transport, and ONNX inference each convert data at their own boundary.
- Runtime and training are separate extensions, so an exported game can leave out the networking and Python tooling.

C++ GDExtensions provide the native libraries and editor-free testing; GDScript is used for scenes and components where it is simpler. See [Module boundaries](#module-boundaries) and the [development contract](docs/development_contract.md).

Design decisions:

- One step-result callback replaces separate reward and end-of-episode callbacks.
- Each environment decides when to cut an episode short (truncation).
- Training uses a simple blocking request-and-response loop; see the [training protocol](docs/protocol.md).
- A policy checks the agent's spaces when it starts.
- Environments cannot be nested inside each other; see the [nesting decision](docs/decisions/environment-nesting.md).

## Current plugin and automation

To install runtime/editor packages, follow [the distribution guide](docs/distribution.md). To find implementation code, tests, and shared interfaces, use [the codebase map](docs/maintenance.md).

[Godot CI](../.github/workflows/godot.yml) checks formatting and dependencies, then runs native unit, inference, and transport suites and headless Godot integration tests on Windows with MSVC. Linux and macOS also run a dependency smoke check. [Plugin packaging](../.github/workflows/godot-packages.yml) builds debug/release runtime libraries for Windows x86_64, Linux x86_64, and macOS arm64. Each package also includes debug/release training libraries and the matching Schola Python wheel. CI checks the extracted native addons in a clean project. Successful main runs distribute dev artifacts, and the [release workflow](../.github/workflows/release.yml) publishes versioned releases with the same packaging workflow ([steps](docs/distribution.md#publish-a-release)). 

Runner jobs have timeouts, and SCons caches save time on the CI. The optional 90-minute gRPC source rebuild runs separately from normal checks.

## Supported toolchain

| Component         | Initial baseline                                             |
| ----------------- | ------------------------------------------------------------ |
| Godot             | 4.7.2                                                        |
| `godot-cpp`       | `10.0.0-stable` (`507ed9d840c01a3c5b2a39af8bb4000bfac30bf5`) |
| C++               | C++17, matching `godot-cpp`                                  |
| Python            | 3.12 in CI; 3.7 or newer for SCons 4.10.1                    |
| SCons             | 4.10.1                                                       |
| Primary CI        | Windows Server 2022, x86-64, MSVC                            |
| Local development | Linux/GCC, Windows/MSVC, and macOS/Apple Clang               |

You can find the pinned dependencies in [`dependencies.lock.json`](dependencies.lock.json). `godot-cpp` and Catch2 are pinned Git submodules. We use ONNX Runtime 1.30.0 (CPU, C API) for the Windows x86_64, Linux x86_64, and macOS arm64 builds. Prebuilt packages repacked from the signature-verified Microsoft NuGet distribution are committed with Git LFS under [`vendor/onnxruntime/`](vendor/onnxruntime/README.md). You can fetch them with `git lfs pull --include="Godot/vendor/onnxruntime/*.tar.gz" --exclude=""`, and confirm the checksum and install the package with `python Godot/tools/setup_onnxruntime.py`. No outside downloads are needed besides these before building the plugin.

Note that only the runtime extension has ONNX Runtime linked. ONNX Runtime has no universal macOS package, so macOS builds use `arch=arm64`.

gRPC 1.80.0 and the Protocol Buffers 31.1 release it bundles are pinned to the same versions as Unreal Schola, pending AMD confirmation. Godot-specific prebuilt packages for Windows x86_64, Linux x86_64, and macOS arm64 are committed under [`vendor/grpc/`](vendor/grpc/), including headers, static libraries, matching generators, licenses, and build provenance. Run `uv run --no-project --python 3.12 python Godot/tools/setup_grpc.py` locally to verify and unpack the host package into the git-ignored `thirdparty/grpc/`; normal installation never compiles or downloads gRPC. CI uses the same installer with its existing Python setup. Missing or incompatible packages fail clearly. See the [package and rebuild guide](vendor/grpc/README.md) for explicit source builds and other platforms. SCons generates GymService bindings from the shared `Proto/` directory into `generated/proto/`. Only the training extension links gRPC and protobuf; Unreal's binaries are not reused.

For an explicit source rebuild on Windows, install the Visual Studio C++ Build Tools and Windows SDK, then run setup from an **x64 Native Tools Command Prompt for VS 2022** or an x64 Visual Studio Developer PowerShell. For Ninja builds, select MSVC explicitly before running setup:

```powershell
$env:CMAKE_GENERATOR = "Ninja"
$env:CC = "cl"
$env:CXX = "cl"
Get-Command cl,ninja,cmake
uv run --no-project --python 3.12 python Godot/tools/setup_grpc.py --from-source --force --work-dir C:\grpc
```

Ninja must be installed and available on `PATH`. Setup selects the static MSVC runtime for gRPC, c-ares, protobuf, and Abseil to match `godot-cpp`. An explicit `--work-dir` is deleted and recreated on each build attempt, including read-only Git pack files; use a directory dedicated to this build. Setup regression tests run locally with `uv run --no-project --python 3.12 python -m unittest discover -s Godot/tools -p test_setup_grpc.py -v`.

Engine-independent C++ unit tests use the pinned Catch2 submodule and live under `tests/unit/`. Build and run them from the repository root with:

```sh
scons -C Godot unit_tests platform=linux target=template_debug -j"$(nproc)"
./Godot/build/tests/schola_core_tests
```

Use the matching platform value on macOS or Windows. ONNX Runtime tests live under `tests/inference/` and build as a separate target, so the core unit tests do not need ONNX Runtime:

```sh
scons -C Godot inference_tests platform=linux target=template_debug -j"$(nproc)"
./Godot/build/tests/schola_inference_tests
```

Tests for the gRPC transport and its Protocol Buffer conversions live under `tests/transport/` and build as a separate target that links gRPC:

```sh
scons -C Godot transport_tests platform=linux target=template_debug -j"$(nproc)"
./Godot/build/tests/schola_transport_tests
```

Godot scene and extension integration tests use pinned GdUnit4 and live under `tests/integration/`. Install and run the integration tests from the repository root:

```sh
python Godot/tools/setup_test_dependencies.py
godot --headless --path Godot --import
godot --headless --path Godot \
  -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd \
  --ignoreHeadlessMode -a res://tests/integration
```

Run only the training-host lifecycle suite with:

```sh
godot --headless --path Godot \
  -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd \
  --ignoreHeadlessMode -a res://tests/integration/training_host_test.gd
```

The focused suite runs against the native Godot environment adapter and covers
multiple environments, episode completion, all three autoreset modes, session
failure handling, and reset-request validation. Build both extensions before
running the suite.

CI runs the same suite headlessly against the supported Godot version.

Use the [manual environment example](examples/manual_environment/README.md)
to check actions, rewards, and episode endings before starting Python. You can
step through the scene one action at a time, reset it with a seed, and inspect
the results. These controls call the runtime's `ScholaTrainingHost` directly,
so they exercise the same episode lifecycle used during training.

Godot has an [upstream race](https://github.com/godotengine/godot/issues/98062) that can abort a completed headless import while editor add-ons are shutting down. If the import reaches completion and exits with status 134, rerun the import command. CI retries this step at most 3 times and still fails persistent import errors.

## Build and run

Install Git, Git LFS, and the supported toolchain above. Clone the source, then run the following from the repository root. The LFS files include native dependency packages and the RaceTrack policies used for playback.

```sh
git clone --recurse-submodules https://github.com/GPUOpen-LibrariesAndSDKs/Schola.git
cd Schola
git lfs install
```

On Linux:

```sh
git submodule update --init --recursive
git lfs pull --include="Godot/vendor/onnxruntime/*.tar.gz,Godot/vendor/grpc/*.zip,Godot/examples/race_track/policies/*.onnx" --exclude=""
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r Godot/requirements.txt
python Godot/tools/setup_onnxruntime.py
python Godot/tools/setup_grpc.py
scons -C Godot platform=linux target=template_debug -j"$(nproc)"
godot --editor --path Godot
```

On Windows, use an x64 Visual Studio developer shell:

```powershell
git submodule update --init --recursive
git lfs pull --include="Godot/vendor/onnxruntime/*.tar.gz,Godot/vendor/grpc/*.zip,Godot/examples/race_track/policies/*.onnx" --exclude=""
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r Godot/requirements.txt
python Godot/tools/setup_onnxruntime.py
python Godot/tools/setup_grpc.py
scons -C Godot platform=windows target=template_debug
godot --editor --path Godot
```

Use Python 3.12 for the virtual environment. `godot` denotes the Godot 4.7.2 executable on PATH; on Windows the console executable is useful for logs. On macOS, use the Linux setup sequence with `platform=macos arch=arm64`, and replace `$(nproc)` with `$(sysctl -n hw.logicalcpu)`. `tools/build.sh` and `tools/test.sh` pick these arguments for you. macOS builds target macOS 14 or newer, the `macos_deployment_target` in `dependencies.lock.json`. The committed gRPC training packages support Windows/Linux x86_64 and macOS arm64. Windows unit tests run from `Godot\build\tests\schola_core_tests.exe`. Build products are copied into the matching `Godot/addons/*/bin/<platform>/` directory and are not committed.

After building, open `examples/race_track/scenes/race_track_inference.tscn` and press F6 to watch the committed policy. Follow the [RaceTrack guide](examples/race_track/README.md) to install the Python training extras, train, export, and evaluate your own policy. The project's default scene is a small extension-loading probe.

The `schola` target contains the runtime extension. The `schola_training` target is a separate training extension and may depend on runtime and core code while implementing the merged transport contracts. The project's main scene is the [component example](examples/components/README.md). The `ScholaRuntimeProbe` and training probe nodes exist only to verify extension registration and loading; they are not production APIs.

Use `scons -C Godot schola platform=linux target=template_debug` for a runtime-only build. The `schola`, `unit_tests`, and `inference_tests` targets do not require gRPC or generate protocol bindings. The default build, `schola_training`, and `transport_tests` require the installed gRPC package.

The extension entry points are stable composition roots. Runtime bindings and inference register through their own `register_types` files, and training-only bindings register through `src/training/bindings/register_types`. Feature branches add registrations only to the hook owned by their module; they do not add production classes directly to the runtime or training composition roots.

## Inspect the Schola UI

Check agent IDs, spaces, and configuration warnings in the Inspector.

### Agent identity

Set `ScholaAgent.agent_id` for a fixed ID, or leave it empty to use the node's
name. Renaming the node changes the fallback ID. IDs must be unique within an
environment; copies of an environment can reuse the same IDs.

`get_agent_id()` returns the saved value, which may be empty.
`get_resolved_agent_id()` returns the effective ID and is what native adapters
use when registering an agent. Neither changes the saved property.

`agent_type` is an optional label for policy sharing. `get_agent_type()` returns
the saved label; `get_resolved_agent_type()` uses that label if set, otherwise
the resolved agent ID. Agents with the same type share a policy in RLlib.

### Space resources and configuration warnings

An observation space describes what an agent sees. An action space describes
what it can do. Schola chooses each space separately, in this order:

1. **Script hook:** use `_define_observation_space()` or `_define_action_space()`
   if present, including inherited hooks.
2. **Components:** when `_observe()` is absent and descendant sensors are present,
   build a Dict space from them. The same applies to `_act()` and actuators.
3. **Inspector:** otherwise, use the assigned `observation_space` or `action_space`
   resource. Both fields start empty.

If no source supplies a required space, startup fails with an error.

The Inspector offers Box, Discrete, MultiDiscrete, MultiBinary, and Dict resources.
Set Discrete and MultiBinary sizes to a positive number. Box defaults to
`float32`; omitted bounds are unbounded. Resources can be embedded in a scene or
saved as `.tres` files. Use **Make Unique** to edit a shared resource independently.

A space hook overrides only its own side. Its Inspector field can stay empty,
and the returned resource is never saved into that field. An invalid hook result
stops startup instead of falling back to the Inspector. If components supply the
observations or actions, the hook's space must match their combined Dict space.

`get_effective_observation_space()` and `get_effective_action_space()` return
Inspector or component spaces. They do not call the space hooks or return their
cached results.

Inspector warnings flag missing spaces, missing behavior hooks, duplicate agent
IDs, and other setup problems. Select the agent for details. Warnings check which
hooks exist without running them, even in `@tool` scripts; returned spaces are
validated at startup. Space hooks only describe data: you still need `_observe()`
and `_act()` or components to provide the behavior.

Do not nest `ScholaEnvironment` nodes, even through grouping nodes. The Inspector
warns and training rejects them. See [the nesting decision](docs/decisions/environment-nesting.md).
Environments need `_get_step_result()`; `_reset_episode()` is optional.

### Define spaces in code

Attach a script to `ScholaAgent` and implement either hook or both. Each returns
a `ScholaSpace`. Here the observation is a dictionary and the action is one of
five choices:

```gdscript
extends ScholaAgent

func _define_observation_space() -> ScholaSpace:
    return ScholaSpaces.dict({
        "image": ScholaSpaces.box([3, 30, 32], 0, 255, ScholaSpaces.UINT8),
        "velocity": ScholaSpaces.box_bounds([3]), # Unbounded float32.
    })

func _define_action_space() -> ScholaSpace:
    return ScholaSpaces.discrete(5)
```

`ScholaSpaces` provides `box()`, `box_bounds()`, `discrete()`, `multi_discrete()`,
`multi_binary()`, and `dict()`. Use helpers and loops for repeated structures.
If you implement only one hook, the other space still comes from components or
the Inspector.

Build spaces from settings available before startup. Schola validates and copies
both spaces at the first successful definition, then reuses those copies across
episode resets. Editing a resource afterward does not change the running spaces;
restart with a fresh scene to apply changes. A failed definition saves neither
space, so you can fix the error and retry. Errors name the agent and failing hook.

For scripts using the removed `_define_spaces()` / `ScholaSpaceDefinition` API,
move the observation and action definitions into their respective hooks and
return each space resource directly.

### Episode endings

Schola does not impose a built-in episode step limit. The environment supplies
termination and truncation results. Implement any desired time or step limit in
your environment's `_get_step_result(agent)` hook by returning `truncated: true`.

The native adapter calls `_act` for all acting agents, then `_observe` and
`_get_step_result` for each agent in scene-tree order. The result hook returns a
Dictionary with these fields:

| Field        | Type                                            | Default  |
| ------------ | ----------------------------------------------- | -------- |
| `reward`     | Finite int or float within float32 range        | Required |
| `terminated` | bool: natural episode ending                    | `false`  |
| `truncated`  | bool: user-defined external cutoff              | `false`  |
| `info`       | Dictionary of String/StringName keys and values | `{}`     |

Both flags may be true. Unknown fields, incorrect types, missing rewards, and
nonfinite or overflowing rewards produce an error naming the agent. Values are
not silently coerced. A missing hook is detected before any action runs. An
invalid returned result is detected after actions have run, so the caller must
end the training session; no partial result batch is published.

```gdscript
extends ScholaEnvironment

@export var episode_length: int = 200 # A setting owned by this environment.

func _reset_episode(_seed: Variant, _options: Dictionary) -> void:
    # Restore your gameplay state here. The adapter resets its step counter.
    pass

func _get_step_result(agent: ScholaAgent) -> Dictionary:
    return {
        "reward": calculate_reward(agent), # Your gameplay reward function.
        "terminated": reached_goal(agent), # Your gameplay ending condition.
        "truncated": get_episode_step() + 1 >= episode_length,
    }
```

`get_episode_step()` counts completed successful steps; add one when deciding
whether the current step reaches your limit. Reset remains a separate optional
`_reset_episode(seed, options)` hook: it returns no step result and awards no reward.
Initial reset observations have empty `info`. The old `_get_reward`,
`_is_terminated`, `_is_truncated`, and `_get_info` hooks are replaced by
`_get_step_result`; they are no longer called.

To exercise the C++ adapter through GdUnit4, build with the test-only driver enabled:

```sh
scons -C Godot platform=windows target=template_debug integration_tests=yes
godot --headless --path Godot --import
godot --headless --path Godot -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd \
  --ignoreHeadlessMode -a res://tests/integration/environment_step_result_test.gd \
  -a res://tests/integration/environment_adapter_test.gd
```

`environment_step_result_test.gd` covers result parsing and callback order.
`environment_adapter_test.gd` covers the rest of the adapter contract:
initialization, seeded resets, action checks before any agent moves, staggered
episode endings, freed agents, and `get_agents()` order.

Use the platform appropriate to your machine. Normal builds omit the driver;
the adapter suites are skipped when it is unavailable.

The driver is a test-only bridge, not a production training host. Running an
ordinary scene does not automatically initialize, reset, or step its environments.
`ScholaTrainingHost` supplies the production host; its integration-test
environment uses `_get_step_result` for reward and completion.

CI builds with `integration_tests=yes` so the adapter suite is exercised. Builds
intended for distribution should omit that option to exclude the test driver.

### Editor and runtime monitor

The **AMD Schola** editor plugin uses GDScript and works in standard Godot without .NET. It is enabled in this project. Reopen the project after updating, or enable it in **Project → Project Settings → Plugins**.

- Open the **Schola** dock beside the Inspector to see which native Schola classes are actually available. Refresh after changing the scene tree. Select a listed node to configure its existing properties in the Inspector.
- Use **Add monitor to current scene** to insert a `CanvasLayer` and `ScholaMonitor`, with editor undo/redo support. You can also search for **ScholaMonitor** in Add Node. Its title and history limit are editable in the Inspector.
- Use **Open interactive UI preview**, then **F6**, to inspect the runtime panel. The button appears in this repository's project, where the preview scene lives. Alternatively open `res://examples/ui_preview/main.tscn` directly. Next step, auto play/pause, new episode, terminate, and truncate operate on explicitly synthetic telemetry. This preview does not run a trainer or implement an RL environment.

The runtime monitor displays episode and step counts, cumulative reward history, per-agent rewards and returns, and termination/truncation state. Feed it real data from the component that owns the lifecycle, on the Godot main thread:

```gdscript
@onready var monitor: ScholaMonitor = $ScholaHUD/ScholaMonitor

func start_display_episode() -> void:
    monitor.begin_episode(1, PackedStringArray(["player"]), 500)

func display_step(reward: float) -> void:
    monitor.record_step({"player": reward}) # Incremental reward, once per step.

func display_episode_end(truncated: bool) -> void:
    monitor.end_episode(truncated)
```

Each `record_step` call represents one environment step. Only IDs declared at the start of that episode are accepted; invalid reward batches are rejected together. Calls after episode end are ignored until the next `begin_episode`. The monitor does not control the environment or automatically end an episode at the displayed limit. The lifecycle owner supplies the actual end event. Missing native capabilities remain labeled unavailable in the editor dock.

After installing the test dependencies described above, run the UI checks with:

```sh
godot --headless --path Godot \
  -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd \
  --ignoreHeadlessMode -a res://tests/integration/ui_test.gd
```

## Reusable sensors and actuators

Place `ScholaSensor` and `ScholaActuator` nodes under a `ScholaAgent` to make your own custom observation and action logic. Extend either node in GDScript, then assign its `space`. You can also set `component_id` yourself; a blank ID uses the node name.

You must implement `_observe() -> Variant` for a sensor or `_act(action: Variant) -> void` for an actuator for them to work properly. To report setup problems in the Inspector and at runtime to the user, optionally implement `_get_component_errors() -> PackedStringArray`.

- **Composition.** The agent collects its sensors and actuators in depth-first scene-tree order, stopping at nested agents, and combines them into Dict spaces with keys `00000000:<id>`, `00000001:<id>`, and so on. Read the keys from `agent.get_effective_observation_space().spaces` and `get_effective_action_space().spaces`. IDs must be unique per kind on an agent.
- **Direct hooks win.** If the agent implements `_observe()` or `_act()` itself, that side uses its own assigned space instead of the components.
- **Fixed layout.** Changing components, IDs, order or spaces after initialization requires recreating the environment or session. The whole action is validated before any actuator runs; actions are not rolled back if a later actuator fails.
- **Unreal mapping.** `ScholaSensor` and `ScholaActuator` play the role of Unreal Schola's sensor and actuator components. Movement sets `CharacterBody3D` velocity instead of accumulating pawn input, teleport adds world-axis offsets as Unreal does, ray queries run on the main thread instead of optional worker tracing, a single generated ray points straight ahead, and cameras read Godot `SubViewport`s instead of SceneCapture.

| Component                  | What it does                                                                                                                                                                                                                                                                                |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ScholaRayCastSensor3D`    | Each ray reports `[tag flags..., hit, normalized distance]` in `[0, 1]`. Use a list of `RayCast3D` paths, or `use_generated_rays` with `origin_path`, `num_rays`, `ray_degrees` and `ray_length` for a fan around local -Z. `tracked_tags` names Godot groups; `draw_debug` draws the rays. |
| `ScholaMovementActuator3D` | Box input sets the enabled local velocity axes of a `CharacterBody3D`. Your body loop still calls `move_and_slide()`.                                                                                                                                                                       |
| `ScholaRotationActuator3D` | Box input rotates a `Node3D` by a local Euler increment in degrees.                                                                                                                                                                                                                         |
| `ScholaTeleportActuator3D` | MultiDiscrete input moves a node by a world-space offset per axis; `sweep=true` stops at obstacles.                                                                                                                                                                                         |
| `ScholaVehicleActuator3D`  | Box input drives a `VehicleBody3D`: steering in `[-1, 1]`, then throttle and brake as one signed value, two separate values, or none (`pedal_mode`).                                                                                                                                        |
| `ScholaVelocitySensor3D`   | Reports the linear velocity of a physics body, in world or local axes, divided by `velocity_scale`.                                                                                                                                                                                         |
| `ScholaPathSensor3D`       | Reports the offset to the nearest point on a `Path3D`, the path direction there, and optionally progress along the path, in the body's frame. `look_ahead` samples further along the curve.                                                                                                 |
| `ScholaCameraSensor`       | Reads rendered `SubViewport` frames as float32 `[channels, height, width]` in `[0, 1]`, in Color, Depth or ColorDepth mode.                                                                                                                                                                 |
| `ScholaFakeCameraSensor`   | Produces the same image layout without rendering, for headless tests.                                                                                                                                                                                                                       |

For camera sensors, check the viewport setup before running your scene:

- The source viewport must match the configured size (at least 2×2), must not use HDR 2D, and must read back as uncompressed RGB8 or RGBA8. Other formats fail with an error naming the format.
- Use `SubViewport.UPDATE_ALWAYS`. Disabled is rejected; When Visible works only while something displays the viewport, and shows an Inspector warning.
- Observations use the latest completed frame, which can be older than the current action, and several steps can read the same frame. Await `RenderingServer.frame_post_draw` before the first reset.
- A headless display has no rendering, so use the fake camera there. For depth, apply the supplied `linear_depth.gdshader` in a separate depth viewport.

Run `components_test.gd`, `components_parity_test.gd` and `camera_sensor_test.gd` with the other integration tests, using a runtime built with `integration_tests=yes`. The rendered camera suites, `camera_render_test.gd` and `camera_capture_test.gd`, need a display: run them with `--rendering-method gl_compatibility` or `mobile` instead of `--headless`.

Open [the interactive component example](examples/components/README.md) to try
keyboard movement, automatic control, and live ray observations with F6.
The [camera target example](examples/camera_target/README.md) runs an exported
policy that turns an agent toward a ball it sees through `ScholaCameraSensor`.

## Train with Python

Add one `ScholaTrainingConnector` node to the scene you want to train, as with Unreal Schola's `AGymConnectorManager`. It trains every `ScholaEnvironment` in the current scene and creates its own `ScholaTrainingHost` as an internal child. On Windows x86_64, Linux x86_64, and macOS arm64, you can [install the training extension and Python client from the ZIP](docs/distribution.md#train-from-a-package) and continue with running the scene below. To build from source, install the committed gRPC package and build both extensions:

```sh
python Godot/tools/setup_grpc.py
scons -C Godot platform=linux target=template_debug -j"$(nproc)"
```

Use the platform options from [Build and run](#build-and-run) on other systems. The default build includes the training extension; `schola_training` builds only that one. The runtime-only `schola` target does not include the connector.

Install Schola's shared Python package into your active Python 3.12 environment from the repository root. Choose the framework you will use:

```sh
python -m pip install -e "Resources/python[sb3]"
# For heterogeneous multi-agent training instead:
python -m pip install -e "Resources/python[rllib]"
```

The Python CLI commands are the same on Windows, Linux, and macOS arm64. Follow the [multi-agent example](examples/multi_agent/README.md) for its full two-shell setup and command.

Start the scene first. On its first physics frame, after every node's `_ready()`, the connector listens on `127.0.0.1:<port>` and waits for Python. Then start Python within `start_timeout_sec`. For the [two-agent number-line scene](examples/multi_agent/README.md), the following RLlib PPO command trains both policies. Windows verification completed 4,096 environment steps; the [verification record](docs/verification.md) has the current run and a script that repeats it. `editor` is the alias of the `external` simulator, which connects to an already running game instead of launching one:

```sh
schola rllib train ppo --timesteps 4000 editor --port 8000
```

For Stable-Baselines3 training and ONNX export, follow the [RaceTrack example](examples/race_track/README.md). It uses the existing Schola SB3 wrapper and handles its dictionary actions. Choose the trainer and policy for the scene's spaces; heterogeneous agents require RLlib.

Once connected, each physics frame waits for Python's next reset or step and runs it, so an action and its reward land on the same frame. The game does not respond while it waits; that is expected during training.

When Python closes a session normally, the connector keeps the port and waits for Python's next session, as Unreal Schola does. `schola rllib train` relies on this: it connects once to read the agents and their spaces, closes, and connects again to train. Each session gets a fresh internal `ScholaTrainingHost`, with the same agent IDs and spaces. Training ends when a session fails, or when Python does not start another session within `start_timeout_sec` of closing one.

- `port` defaults to 8000. `-ScholaPort=<n>` on the command line overrides it, as in Unreal Schola, and is also accepted after `--` as a user argument.
- `start_timeout_sec` (default 45 s) matches the Python client's `environment_start_timeout`. `step_timeout_sec` defaults to 60 s. Set either to 0 to wait forever.
- `is_training()` is true while a session is running. `session_closed()` is emitted each time Python closes a session normally. `training_finished(error: String)` is emitted once, when training ends: with an empty string when Python finished normally, otherwise with the reason, which is also pushed as an error.

The connector does nothing in the editor. Keep it in a training-only scene: exported games normally exclude `addons/schola_training/`. For the gRPC calls, error codes, and session states, see the [training protocol](docs/protocol.md).

### Multiple agents

Every `ScholaAgent` under a `ScholaEnvironment` is trained in the same episode, as in Unreal Schola. The [two-agent example](examples/multi_agent/README.md) shows the pattern.

- **Identity.** Python identifies agents by their resolved agent ID (`agent_id`,
  or the node name), and lists them sorted by ID, not in scene order. IDs and
  spaces are fixed when the session starts and stay the same for every episode,
  and for every session if Python reconnects. Two agents with the same ID in one
  environment stop the session from starting.
- **Spaces.** Each agent declares its own observation and action spaces, which may differ. Agents with the same `agent_type` share a policy in RLlib.
- **Steps.** Python sends one action per unfinished agent. All of them act, in
  scene-tree order, before any agent is observed, so every observation sees the
  same world. `_get_step_result(agent)` then runs once per agent, so each agent
  can get its own reward, or the environment can give every agent a shared team
  reward.
- **Episode endings.** Each agent ends its own part of the episode by returning
  `terminated` or `truncated`. A finished agent no longer acts, and Python
  receives its final result unchanged on each later step. The episode ends when
  every agent has finished.
- **Protocol errors.** A step that leaves out an unfinished agent's action, or
  acts for a finished or unknown agent, is rejected before any agent moves, and
  it ends the training session.

Train agents with different spaces using RLlib (`schola rllib train`), which
gives each agent its own policy and handles agents finishing on different steps.
Schola's SB3 wrapper requires every agent to share one observation and action
space, and every agent in an environment to finish on the same step.

## Running a trained policy

A policy exported to ONNX runs inside Godot without Python.

1. Create a `ScholaOnnxPolicy` resource and set `model_path` to your `.onnx` file.
2. Add a `ScholaInferenceStepper` node, set its `policy` to that resource, and list the `ScholaAgent` nodes to drive in `agents`.

The stepper loads the model, checks it against the agents' spaces, and every physics frame observes, runs the model, and applies the actions.

**From code.** Add or remove agents while the game runs, for example when enemies spawn or die:

```gdscript
$ScholaInferenceStepper.add_agent($Enemy)
$ScholaInferenceStepper.remove_agent($Enemy)
```

To run the model in your own loop instead of the stepper:

```gdscript
@export var policy: ScholaOnnxPolicy
var state: ScholaPolicyState

func _ready() -> void:
    policy.initialize($Enemy)
    state = policy.create_state()

func take_turn() -> void:
    var action = policy.infer($Enemy._observe(), state)
    $Enemy._act(action)
```

`state` holds the memory of recurrent models; for other models you can leave it out. The observation must be in the agent's final space, so use the stepper for agents with observation adapters such as `ScholaStacker`.

**Observation stacking.** To let the policy see recent observations, add a `ScholaStacker` to the agent's `observation_adapters`:

- Keep `observation_space` and `_observe()` in the original format. Adapters apply in array order, and the agent reports the final space.
- Output kind: Box stacks along an axis; Dict adds a slot suffix to each key. Slot 0 is the newest.
- Empty slots use `default_point`, or the input space's default if it is unset.
- Agents can share one stacker; each keeps its own history.
- Training clears the history at each episode start. With local inference, call the stepper's `reset_state(agent)` or `reset_states()` yourself.

**Exporting your game.** In the export preset, add `*.onnx` to the non-resource files and exclude `addons/schola_training/*`. ONNX Runtime ships automatically with the runtime add-on. Release exports need the extension built with `target=template_release`.

See the [inference guide](docs/inference.md) for recurrent models, the model contract, and error handling.

## Dynamic training populations

The [respawn example](examples/respawn/README.md) trains a population that changes during each episode with RLlib, and shows how to avoid an RLlib limitation with same-step respawns.

Training definitions declare all **possible agent IDs** and their spaces once.
The active population may then change during an episode or between resets. By
default, the initial `ScholaAgent` descendants supply those definitions. For
future spawns, override `ScholaEnvironment._get_possible_agents()` to return an
`Array[ScholaAgent]` of definition templates for all possible IDs. Templates may
be outside the environment; the game owns their lifetime. Only actual
`ScholaAgent` descendants participate in the episode.

For example, keep definition-template nodes in a sibling container and assign
references through an exported array on your environment script:

```gdscript
@export var agent_templates: Array[ScholaAgent] = []

func _get_possible_agents() -> Array[ScholaAgent]:
    return agent_templates
```

The array must include every possible ID, including agents present initially.
Each spawned copy gets a unique unused ID from this declared roster.

Spawn a descendant with a declared ID, matching spaces, and matching
`agent_type`. Set `agent_id` explicitly so a node name collision cannot silently
change its identity. Schola returns a new agent's first observation with zero
reward, and Python supplies its first action on the following step.

In environments that override `_get_possible_agents()`, removing a live agent
finishes its trajectory. If `_get_step_result()` already ran, the departure
keeps the collected observation, reward, and info. Return `truncated: true` from
that hook for an external cutoff such as despawning at a level boundary. If the
node leaves before the hook runs, Schola sends the last observation with zero
reward and marks it terminated. Use `queue_free()` for removal from a gameplay
callback. An agent whose action was skipped due to detachment still finishes if
reattached later in the same step. Fixed-population environments report a freed
or removed agent as a training error.

Keep a published agent's resolved ID stable until reset. Renaming it between
requests or during dispatch closes the session before the stale action runs. An
ID that terminates or truncates is retired until reset. A node spawned with a
retired ID is ignored for the rest of that episode. Replacing a still-active
node with another using the same ID closes the session. To train a respawn in
the same episode, use a new declared ID such as `player_spawn_2` after
`player_spawn_1` dies.

At reset, IDs may be reused with entirely new nodes. The initial roster reflects
the live population after reset and observation callbacks. Unused possible IDs
never need actions or delay completion. An episode completes when all observed
agents finish. An empty initial roster accepts an empty action map to discover
births.

This preserves the existing Python/protobuf possible-agent contract. It supports
a varying population within a declared capacity, rather than adding new space
definitions during training. Use a client supporting dynamic multi-agent rosters
(such as RLlib); SB3's fixed-size vector interface still requires fixed
populations.

### Pause and resume training agents

Set `agent.training_paused = true` to suspend a live agent without terminating
its trajectory. Set it back to `false` to resume the same ID and node within the
episode. This affects training participation only; Godot processing and physics
continue normally.

```gdscript
waiting_unit.training_paused = true
# Later, when this unit can participate again:
waiting_unit.training_paused = false
```

Actions always match the last published roster. If a pause is requested after an
observation was published, Schola still runs the action requested for that
observation and collects its result. The pause takes effect at the step
boundary: the response omits the agent, and the client stops sending actions for
it. On resumption, a fresh observation and the held reward and info complete
that action. The next action is requested for the fresh observation. Agents
paused before their first published observation have no pending action and join
with zero reward when ready.

Observed paused agents keep the episode open, including when all agents are
paused. Continue stepping with empty action maps while Godot gameplay schedules
resumption. Initially paused agents are omitted from reset and participate only
after their first observation; unused IDs do not hold an episode open. Reset
preserves the property unless your `_reset_episode` changes it. Removing a
paused node still produces a terminal transition with any held reward. An ID
that has finished stays retired until reset. Pause state does not permit
same-episode node replacement.

Use the updated Schola RLlib adapters for this scheduling behavior; they track
agents ready for actions separately from all episode participants. SB3 still
requires fixed populations and does not support pausing training agents.

To run the end-to-end RLlib sampler regression, build and import the Godot
project as above, install the Python test dependencies and the `rllib` extra,
then run from the repository root:

```sh
SCHOLA_TEST_GODOT=/path/to/godot python -m pytest \
  Test/rllib/test_godot_dynamic_population.py -n 0
```

## Known limitations

- **Camera capture needs a display.** Headless training works only with non-visual sensors or the fake camera. Camera sensors read the last completed rendered frame.
- **The macOS package is not notarized.** Clear its quarantine flag after downloading it; see [macOS: Gatekeeper and quarantine](docs/distribution.md#macos-gatekeeper-and-quarantine).
- **RLlib old-stack attention and sequence policies cannot be exported to ONNX.** This is a limitation of Schola's shared Python exporter. The Godot plugin already reads sequence metadata when such a model exists.
- **RLlib ends an episode early on some same-step respawns.** Keep at least one agent that RLlib already knows alive in any step where an agent is born. The [respawn example](examples/respawn/README.md#rllib-and-same-step-respawns) shows how.
- **Stable-Baselines3 needs a fixed population.** Use RLlib for scenes where agents join, leave, or pause.
- **The training connector has no authentication or TLS.** Train only on trusted local machines.

Details and reproduction steps are in the [verification guide](docs/verification.md#known-limitations).

## Troubleshooting

| Symptom                                                                      | Fix                                                                                                                                                          |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Godot reports `Cannot get class 'ScholaEnvironment'` or another Schola class | The native extension is missing, built for another platform, or out of date. Copy the whole `addons/schola/` folder from one package, or rebuild with SCons. |
| `Cannot get class 'ScholaTrainingConnector'`                                 | The training add-on is missing. Copy `addons/schola_training/` from the same package, or build it with the gRPC package installed.                           |
| macOS says a library cannot be opened                                        | Clear the download quarantine as described in [macOS: Gatekeeper and quarantine](docs/distribution.md#macos-gatekeeper-and-quarantine), then restart Godot. |
| A `.onnx` policy will not load and the file is tiny                          | Git LFS did not download it. Run `git lfs install`, then `git lfs pull`.                                                                                     |
| A policy loads but reports that spaces do not match                          | The model was trained for different sensors or actuators. Retrain after changing an agent's components.                                                      |
| Python cannot connect, or the connector times out                            | Start the training scene first, use the same port in Godot and Python, and connect within `start_timeout_sec` (45 s by default).                             |

More fixes: [installation troubleshooting](docs/distribution.md#troubleshooting) and [RaceTrack troubleshooting](examples/race_track/README.md#troubleshooting).

## Directory structure

Two libraries: `schola` (runtime, shipped in games) and `schola_training` (gRPC, training only). The runtime library holds everything a game needs to run agents and trained policies. The training library only adds the connection to Python, so shipped games can exclude it and still run inference.

Everything lives under `Godot/`:

- `src/` holds the C++ source, split into layers. Each layer has one job, explained in [Module boundaries](#module-boundaries).
  - `core/` is plain C++. It does not touch Godot or any third-party library, so the same logic is shared by both libraries and tested on its own. Its folders are:
    - `common/`: IDs and the status values every layer uses to report errors.
    - `spaces/`: observation and action spaces, and the points (values) inside them.
    - `environment/`: the environment and agent interfaces.
    - `lifecycle/`: step, reset and autoreset coordination.
    - `adapters/`: observation transforms, such as stacking recent observations.
    - `connector/`: the connector loop, which works the same for every transport.
    - `policy/`: the policy and policy state interfaces.
    - `stepper/`: the observe, think and act loop used for inference.
  - `bindings/` connects the core to Godot. It holds every node and resource users work with. Its folders are:
    - `environment/`: `ScholaEnvironment` and `ScholaAgent` nodes.
    - `spaces/`: the space resources shown in the Inspector, and `ScholaSpaces` for building them in code.
    - `components/`: the `ScholaSensor` and `ScholaActuator` base nodes.
    - `adapters/`: observation adapter resources.
    - `lifecycle/`: `ScholaTrainingHost`, which the training library calls to step and reset environments.
    - `inference/`: the ONNX policy and inference stepper nodes.
  - `inference/` runs ONNX policies with ONNX Runtime. `runtime/` registers the runtime library's classes with Godot.
  - `transport/grpc/` is the gRPC server and the conversion to and from Protocol Buffer messages. `training/bindings/` holds the training connector node and the backend that talks to the runtime library.
  - `interop/` converts between Godot values and core types. Both libraries use it.
- `addons/` holds the packaged `schola` and `schola_training` add-ons that are copied into Godot projects.
- `examples/` holds runnable scenes:
  - `race_track/` is the full example. It covers training, evaluation and playing back a trained ONNX policy.
  - `camera_target/`, `multi_agent/`, `respawn/` and `components/` each show one feature: camera image observations, two agent types in one environment, agents joining and leaving during an episode, and sensors and actuators.
  - `manual_environment/` steps an environment by hand for debugging, and `ui_preview/` shows the monitor UI with fake data.
- `tests/` holds four test suites:
  - `unit/`: Catch2 tests for the core, which run without Godot.
  - `inference/`: ONNX model compatibility and policy tests.
  - `transport/`: gRPC session and message conversion tests.
  - `integration/`: GdUnit4 tests that run inside Godot and cover scenes, bindings, lifecycle and UI.
- `docs/` holds the development contract, user guides and design decisions. `tools/` holds the build, dependency setup, packaging and test scripts.

## Module boundaries

Each layer in `src/` has one job, and new code goes in the layer whose job it matches. User-facing Godot APIs belong in `bindings/`. `runtime/` and `training/` only register and set up their library. They do not define user story APIs.

| Layer             | What it covers                                                         | Library  | Depends on                                                             |
| ----------------- | ---------------------------------------------------------------------- | -------- | ---------------------------------------------------------------------- |
| `core/`           | Spaces, environments, lifecycle, connector loop and policies           | both     | Standard C++ only                                                      |
| `bindings/`       | Godot nodes, resources and the Inspector                               | runtime  | `core`, `interop`, `inference`, Godot                                  |
| `inference/`      | ONNX policies without Python. The only layer with ONNX Runtime headers | runtime  | `core`, ONNX Runtime. `register_types` also uses `bindings/inference/` |
| `interop/`        | Godot values ↔ core types                                              | both     | `core`, `godot-cpp`                                                    |
| `transport/grpc/` | `GrpcConnector`, the server Python connects to                         | training | `core`, gRPC, Protocol Buffers                                         |
| `training/`       | `ScholaTrainingConnector` and `HostTrainingBackend`                    | training | `core`, `interop`, `transport`, Godot                                  |
| `runtime/`        | Registers the runtime classes                                          | runtime  | `bindings`, `inference`                                                |

To elaborate on each layer:

- Spaces: `schola::Space` describes a Box, Discrete, MultiDiscrete, MultiBinary or Dict space, and `schola::Point` holds a value in one of those spaces. Errors are reported as a `schola::Status` from `core/common/`: `INVALID_DATA` for an invalid space definition and `INVALID_ARGUMENT` for a point that does not fit its space. Dict entries keep their order, and that order sets the flattened layout sent to Python.
- Adapters: a `schola::ObservationAdapter` changes an agent's observations and reports its output space before training or inference starts, so Python and the policy see the final shape. The agent node applies its adapters in the order they are configured. `BoxStacker` and `DictStacker` keep a fixed-length history of recent observations and follow Unreal Schola's stacking rules. Index 0 is the newest observation. Each adapter holds one agent's history and clears it at the start of every episode.
- gRPC: `GrpcConnector` receives calls on gRPC threads. Each call is handed to the Godot main thread, which does the work and replies. Keeping gRPC in its own layer keeps networking out of the core and out of games that only run inference.
- Training and runtime: `HostTrainingBackend` calls the runtime's `ScholaTrainingHost` by method name, such as `step` and `reset`. Spaces are passed as Dictionaries and points as Variants, converted by `interop/`. This way, the training library never links the runtime library's C++ classes.
- Inference: `inference/` runs ONNX policies inside the game, with no Python process or training connection. It implements the interfaces from `core/policy/` and `core/stepper/`. Its Godot classes live in `bindings/inference/` and are registered by `inference/register_types`.
- Policy state: the design follows Unreal Schola's policy state model. A policy holds no per-agent data, so one loaded model can serve many agents. Each agent's memory, such as the hidden tensors of a recurrent model, is a `schola::PolicyState` created by `Policy::create_initial_state()` and owned by the caller. Policies without memory use `EmptyPolicyState` (Unreal: `UStatelessPolicyState`), so a state is never null. `SimpleStepper` keeps one state per agent, in the order agents were added.

Note that Schola for Godot differs from Unreal Schola in three ways, following the development contract and Godot conventions:

1. The core returns a `schola::Status` instead of logging errors.
2. `add_agent()` returns the agent's index through an output parameter and rejects an agent that was already added. Unreal adds a second entry, which acts on the same agent again every step.
3. `ScholaInferenceStepper`, the Godot class, takes agent nodes instead of indices and returns a Godot `Error`.

## Dependency direction

Every layer depends on the core. The core does not depend on other layers. In other words, dependencies always point toward the core, never away from it.

- Runtime library: `runtime` depends on `bindings` and `inference`, since it registers their classes. `bindings` depends on `inference` for the policy nodes and on `interop` for value conversion. All of them depend on the core.
- Training library: `training` depends on `transport/grpc` for the server and on `interop` for value conversion. All three depend on the core.
- The core does not touch Godot, gRPC, Protocol Buffers or ONNX Runtime headers. This means it can be built and tested without any of them, which is how the Catch2 unit tests run.
- `interop/` depends only on the core and `godot-cpp`, so both libraries can include it without pulling in each other's code.
- The two libraries do not include each other. Training reaches runtime only by calling bound Godot methods, and runtime never depends on training. This is what allows a shipped game to exclude the training library.

## Feature map

Use this table to find the main code for each feature.

| Feature                                  | Primary location                                                                                           |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Environments and agents                  | `src/core/environment/`                                                                                    |
| Observation and action spaces            | `src/core/spaces/`                                                                                         |
| Python training connector                | `src/core/connector/`, `src/transport/grpc/`, `src/training/bindings/`, and `addons/schola_training/`      |
| Episode lifecycle                        | `src/core/lifecycle/` and the Godot-facing training host                                                   |
| Godot nodes and Inspector configuration  | `src/bindings/`                                                                                            |
| Running and shipping an ONNX policy      | `src/core/policy/`, `src/core/stepper/`, `src/inference/`, `src/bindings/inference/`, and `addons/schola/` |
| Reusable sensors and actuators           | `src/bindings/components/` and `addons/schola/components/`                                                 |
| Debugging an environment without Python  | `examples/manual_environment/` and the `ScholaMonitor` UI in `addons/schola/ui/`                           |
| Observation stacking                     | `src/core/adapters/`                                                                                       |
| Camera observations                      | `addons/schola/components/camera_sensor.gd` and `examples/camera_target/`                                  |
| Multiple agents                          | `examples/multi_agent/` and `tests/integration/multi_agent_training_test.gd`                               |
| Production example                       | `examples/race_track/`                                                                                     |
| Recurrent state from ONNX metadata       | `src/inference/`                                                                                           |
| Spaces defined in code                   | `src/bindings/environment/schola_agent.*` and `src/bindings/environment/godot_agent_adapter.*`             |

The header files in each listed location define that feature's current
interfaces. If an interface is shared across features, changes need review from
both the contributors who provide it and those who use it.

## Format C++ code

Use clang-format 17 with [`Godot/.clang-format`](.clang-format). The [`Godot/.editorconfig`](.editorconfig) file configures compatible whitespace and line-ending defaults for supported editors. Coding conventions that are not enforced mechanically belong in the [development contract](docs/development_contract.md#c-conventions).

Install the pinned formatter package on Linux, macOS, or Windows:

```sh
python -m pip install --require-hashes -r Godot/requirements-format.txt
```

From the repository root, format all tracked Godot C++ files with:

```sh
git ls-files ':(glob)Godot/**/*.cpp' ':(glob)Godot/**/*.h' | xargs clang-format -i
```

Check formatting without modifying files with:

```sh
git ls-files ':(glob)Godot/**/*.cpp' ':(glob)Godot/**/*.h' | xargs clang-format --dry-run --Werror
```

Run the check before opening a pull request. Format only Schola's own source files, not third-party or generated code. Repository workflow, testing expectations, generated-file rules, and review requirements are defined in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
