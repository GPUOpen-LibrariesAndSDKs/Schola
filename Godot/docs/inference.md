# Inference in Godot

Run a trained Schola policy inside Godot without Python, and ship it in an exported game. For a complete working example, see [RaceTrack](../examples/race_track/README.md).

Inference runs on the CPU with ONNX Runtime 1.30.0, which ships with the `addons/schola/` runtime add-on in the release packages. To build it from source, see [For Schola developers](#for-schola-developers). Supported spaces are Box, Discrete, MultiDiscrete, MultiBinary, and a Dict of those. Nested Dicts are not supported, matching the Python exporter.

## Export a policy to ONNX

Skip this if training already exported one.

```bash
# Stable-Baselines3
schola sb3 export --policy-checkpoint-path <CHECKPOINT_PATH> --output-path <ONNX_PATH> --algorithm <ALGORITHM>

# RLlib
schola rllib export --policy-checkpoint-path <CHECKPOINT_DIR> [--output-path <OUTPUT_DIR>]
```

Copy the `.onnx` file into your project, for example `res://models/agent.onnx`. Godot does not import `.onnx` files; Schola reads them directly.

## Quick start

1. **Agent.** Add a `ScholaAgent` node, for example as a child of the body it controls. Set its `observation_space` and `action_space` to the spaces used in training, and attach a script. `_observe()` returns a value in the observation space, and `_act()` receives a value in the action space:

   ```gdscript
   extends ScholaAgent

   @export var speed := 200.0
   @onready var body: CharacterBody2D = get_parent()

   func _observe() -> Variant:
       return PackedFloat32Array([body.global_position.x, body.global_position.y, body.velocity.x])

   func _act(action: Variant) -> void:
       body.velocity.x = action[0] * speed
   ```

2. **Policy.** Create a `ScholaOnnxPolicy` resource (**New Resource > ScholaOnnxPolicy**), set `model_path` to the `.onnx` file, and save it as a `.tres` file. One policy can serve any number of agents with the same spaces.

3. **Stepper.** Add a `ScholaInferenceStepper` node and set its `policy` and `agents`. Turn off `enabled` to pause it without removing the node, for example during a cutscene.

When the game runs, the stepper loads the policy, initializes it from the first agent's spaces, adds every listed agent, and steps them every physics frame, keeping one policy state per agent. Nothing runs in the editor.

## Agents at runtime

Add and remove agents while the game runs, for example when enemies spawn or die:

```gdscript
$ScholaInferenceStepper.add_agent($Enemy)       # Returns OK or an Error.
$ScholaInferenceStepper.remove_agent($Enemy)    # Returns 1, or 0 if the agent wasn't added.
```

- The `agents` list is read only when the game starts. After that, use `add_agent()`.
- Add the agent to the scene first. Each agent can be in a stepper only once. Otherwise `add_agent()` returns `ERR_INVALID_PARAMETER`; a duplicate also emits `inference_failed` and keeps the existing entry.
- An agent that leaves the scene tree, including through `remove_child()` or `reparent()`, is removed automatically. Call `add_agent()` again to bring it back.
- Inside `_observe()` or `_act()`:
  - Add with `stepper.call_deferred("add_agent", agent)`. Immediate additions return `ERR_BUSY`.
  - Remove with `queue_free()`. Immediate removal stops the current step with an error before later agents act, and actions already applied are not rolled back.
  - Never call `free()` on the stepper or its parent. Use `queue_free()`.

## Swapping or reloading a policy

- Replacing the stepper's `policy` removes its agents and reports an error; add the agents again. Inside `_observe()` or `_act()`, use `set_deferred("policy", value)`.
- Call `load()` early, for example during a loading screen, to avoid a pause when the first agent appears. Call it again after changing `model_path`.
- After `load()`, every step fails until you call `initialize()` again or remove and re-add all agents. If the spaces changed, remove all agents first.
- After `load()`, old states are accepted only if the new model's state tensors have the same sizes. Create new states with `create_state()` after every reload.

## Episodes and resets

Recurrent models and observation stacking keep a history for each agent. Recurrent state starts at zero, and a stacker's history starts filled with its `default_point`. When an agent's episode restarts, call `reset_state(agent)` or `reset_states()` on the stepper. In a custom loop, call `reset()` on the agent's `ScholaPolicyState`.

## Custom loop

For a loop you control, such as a turn-based game, call the policy directly:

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

- `initialize()` loads the model if it is not loaded yet or `model_path` changed, then checks the agent's spaces against it. Call it before `create_state()` and `infer()`.
- For a model without memory, you can leave out `state`.
- `infer()` expects the observation in the agent's final space. GDScript cannot run observation adapters such as `ScholaStacker` by hand, so use the stepper for agents with adapters.

## Exporting your game

In the export preset, under **Project > Export > Resources**:

1. **Filters to export non-resource files/folders:** add `*.onnx`. Godot skips `.onnx` files by default.
2. **Filters to exclude files/folders:** add `addons/schola_training/*`. Shipped games do not need the training add-on.

`schola.gdextension` declares ONNX Runtime as a dependency, so Godot copies it next to the extension. Models are read with `FileAccess`, so `res://` paths work inside the exported `.pck`, and so do `user://` and absolute paths. Release exports need the `template_release` build of the extension; without it, the export fails.

## Errors

Errors never stop the game:

- Methods that can fail return a Godot `Error`. `infer()` and `create_state()` return `null` instead.
- Each failure is printed with `push_error()`, prefixed with the class and method, such as `ScholaOnnxPolicy.load: cannot read 'res://enemy.onnx'`. The stepper prints a repeated failure only once, until a step succeeds or the message changes.
- `get_last_error()` on `ScholaOnnxPolicy` and `ScholaPolicyState` returns the last failure. Each call that can fail clears it, so read it right after the call.
- The stepper also emits `inference_failed(message)`. Startup errors fire before a parent's `_ready()`, so connect the signal in the Inspector to catch them.
- If one agent's `_observe()` or `_act()` fails, the other agents still act. An agent whose `_observe()` failed reuses its last observation.
- The Inspector warns about a stepper without a policy, with an empty `model_path`, or with an agent path that is not a `ScholaAgent`.

| Error                   | Meaning                                                                                                                                    |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `ERR_FILE_NOT_FOUND`    | The file at `model_path` does not exist                                                                                                    |
| `ERR_FILE_CANT_OPEN`    | `model_path` is empty or cannot be opened, such as a folder                                                                                |
| `ERR_FILE_CORRUPT`      | The file at `model_path` is empty                                                                                                          |
| `ERR_INVALID_DATA`      | The file is not a valid model, the model does not fit the agent's spaces, or an agent's spaces differ from the other agents in the stepper |
| `ERR_INVALID_PARAMETER` | A value does not match its space, or a state does not fit the model                                                                        |
| `ERR_UNCONFIGURED`      | A required step was skipped, such as `initialize()` before `infer()`                                                                       |
| `FAILED`                | The model failed to run                                                                                                                    |

## Reference

### Recurrent models

Inputs whose names begin with `state_in` and outputs whose names begin with `state_out` are recurrent state, for example `state_in_h` and `state_out_h`. They are paired in model order, so the model needs the same number of each, and every state tensor must be float. Without them, the model is stateless and `is_recurrent()` returns false.

Each inference reads the agent's state and commits the new state only if it succeeds, so a failed inference leaves that agent's state unchanged. If a stepper fails partway through a step, the agents before the failing one keep their new state.

If a state input has a sequence dimension right after the batch dimension, the state keeps a history: each step drops the oldest entry and appends the newest. The length comes from metadata that Schola's exporter writes for each state input as `<input>.has_seq_dim`, `<input>.max_seq_len` and `<input>.seq_dim`, for example `state_in_h.max_seq_len`. It cannot be set by hand; `get_state_sequence_lengths()` returns it.

- A sequence dimension with no declared length uses one entry, and `initialize()` warns once to re-export the model with Schola.
- RLlib LSTM exports have no sequence dimension, so they keep a single entry.
- Loading fails if `has_seq_dim` is not `True`, `true`, `1`, `False`, `false` or `0`; `max_seq_len` is not an integer from 1 to 65536; `seq_dim` is not 1; or the length contradicts a fixed sequence dimension in the tensor shape.

### Model contract

Models must use the layout produced by Schola's Python exporter. Dimension 0 is a dynamic batch dimension.

| Space         | Tensor name                       | Input element type         | Output element type        | Shape             |
| ------------- | --------------------------------- | -------------------------- | -------------------------- | ----------------- |
| Box           | `obs` / `action`, or the Dict key | Any numeric type           | `float` or `double`        | `[batch, *shape]` |
| Discrete      | `obs` / `action`, or the Dict key | `int64` or `int32`         | `int64` or `int32`         | `[batch]`         |
| MultiDiscrete | `obs` / `action`, or the Dict key | `int64` or `int32`         | `int64` or `int32`         | `[batch, n]`      |
| MultiBinary   | `obs` / `action`, or the Dict key | `int8`, `uint8`, or `bool` | `bool`, `int8`, or `uint8` | `[batch, n]`      |

Every non-state input and output must match a space, and every space must match a tensor. Otherwise `initialize()` fails and names the mismatched tensor.

Box actions are clamped to the action space, because trained models can output values past its bounds. A Discrete or MultiDiscrete action outside its space is not changed: the stepper rejects it for that agent only, and `infer()` returns it as it is.

> **Note:** With RLlib's default `normalize_actions`, training rescales Box actions to the bounds, but the exported model does not. Use Box action bounds of -1 to 1 with RLlib.

## For Schola developers

### Building ONNX Runtime

The pinned ONNX Runtime packages are committed with Git LFS under `Godot/vendor/onnxruntime/`, repacked from Microsoft's signed NuGet release. Fetch them, install the one for your platform, then build the runtime extension:

```bash
git lfs pull --include="Godot/vendor/onnxruntime/*.tar.gz" --exclude=""
python Godot/tools/setup_onnxruntime.py
scons -C Godot schola platform=<PLATFORM> target=template_debug
scons -C Godot schola platform=<PLATFORM> target=template_release   # Only for release exports.
```

The script checks the package against `Godot/dependencies.lock.json`, verifies its SHA-256 checksum, and unpacks it into the git-ignored `Godot/thirdparty/onnxruntime/`; nothing is downloaded. Packages exist for Windows x86_64, Linux x86_64 and macOS arm64 (add `arch=arm64` on macOS). Only the `schola` runtime extension links ONNX Runtime, and the build copies its library into `addons/schola/bin/<PLATFORM>/`. The training extension never links it.

### C++ API and policy state

```cpp
schola::OnnxPolicy policy;
policy.load_model(bytes.data(), bytes.size(), "agent.onnx");
policy.init(definition);

std::unique_ptr<schola::PolicyState> state;
policy.create_initial_state(state);

schola::Point action = definition.action_space.make_point();
policy.think(observation, *state, action);
```

`schola::PolicyState` is the data a policy carries between steps, such as recurrent tensors. It is separate from the policy, so one policy serves many agents while each agent keeps its own state. The caller owns the state from `create_initial_state()` and passes it to every `think()` call, which advances it in place. `schola::SimpleStepper` owns one state per entry, and `ScholaPolicyState` wraps one for GDScript. Stateless policies use `schola::EmptyPolicyState`, so a state is never null. `copy_from()` copies a state of the same type and size, and `reset()` returns it to the start of an episode.

### Differences from Unreal Schola

The Godot runtime follows Unreal Schola's policy state design, with these differences:

- Core C++ functions return `schola::Status` instead of logging, and Godot methods return `Error`.
- `SimpleStepper::add_agent()` reports the new index through an output parameter.
- `ScholaInferenceStepper` takes agent nodes instead of indices.
- Models load from bytes through `FileAccess` instead of an imported asset.
- There is no pipelined stepper; inference runs synchronously on the main thread.
- Unreal Schola does not read the sequence-length metadata; its `MaxStateSequenceLength` is set by hand.
