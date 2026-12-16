# Modular sensors, actuators, and visual training

Add components using **Add Component > Schola > Sensors** or **Schola > Actuators**. Drag each component into the corresponding **Sensors** or **Actuators** list on **Schola Agent**. Components implement `ISensor` / `IActuator`; custom implementations continue to work. Use unique keys within each list and keep them unchanged for a session/model. Duplicate keys warn and the last assigned component wins, matching ScholaAgent. Physics ownership and held commands use that same effective actuator selection.

## Sensors

| Component | Configuration | Observation |
| --- | --- | --- |
| Position Sensor | World (default) or Local coordinates | Existing position vector |
| Raycast Sensor | Ray count (default 5), horizontal spread (90°), maximum distance (20), layer mask, trigger policy, tracked tags | One flat Box `[0,1]`. Per ray: tag flags in Inspector order, hit flag, distance / maximum distance. Misses are all zero, matching Unreal. Rays run left to right; full-circle fans do not duplicate endpoints. |
| Camera Sensor | Assigned Camera, width/height (default 84×84, minimum 36), grayscale | Float Box `[0,1]` in CHW order: `(3,H,W)` RGB or `(1,H,W)` grayscale, top row first. One fresh synchronous render per observation. |

Initializing or collecting from a Raycast Sensor outside a loaded scene with valid 3D physics throws an actionable error. Invalid scene configuration cannot be reported as an empty fan of misses.

Select the raycast component to see hit/miss gizmos in Scene view. Raycasts exclude the owning agent's colliders, including Rigidbody targets referenced by its physics actuators, and return the nearest remaining hit in that physics scene. Tags label what was hit; they do not make intervening untracked walls transparent.

Camera observations support Built-in and URP Base Cameras with StandardRequest support. A disabled dedicated Camera avoids an extra display render; the sensor renders it explicitly. The sensor owns and releases its render/readback textures and restores camera/render-target state after each observation. Run with graphics enabled: `-nographics` cannot produce images. HDRP, GPU inference, players/IL2CPP, and 2D physics are not certified by this feature.

## Actuators

| Component | Configuration | Action |
| --- | --- | --- |
| Translate Actuator | Displacement bounds and World (default) or Local coordinates | Existing translation |
| Movement Actuator | Dynamic Rigidbody (falls back to parent), enabled axes (XZ), acceleration (10), **Body Relative Axes** (on by default) or world axes | Box `[-1,1]`, enabled axes in X/Y/Z order; acceleration applied every physics tick |
| Rotation Actuator | Rigidbody or optional child Aim Target, enabled axes (Y), scale, **Target Relative Axes** (on by default) or world axes | Box `[-1,1]`. Body uses angular acceleration in degrees/s²; Aim Target applies degrees per decision. A dynamic body must use the Rigidbody path. |
| Teleport Actuator | Rigidbody or own Transform, axes (XZ), per-axis step distance, **Body Relative Offset** (off by default), clear velocity | Relative step once per decision. **Native Discrete**: MultiDiscrete, three choices per axis: stay=0, positive=1, negative=2. **SB3 Continuous**: Box `[-1,1]`, negative/stay/positive selected around the inclusive dead zone (default ±0.33). |

### Reference frames

`PositionSensor.Coordinates` and `TranslateActuator.Coordinates` use `CoordinateSpace`: World means world position/translation; Local means the Transform parent’s `localPosition` frame (including the parent’s rotation/scale). World is their default.

The physics actuator toggles deliberately name a different frame. **Body Relative Axes** makes Movement force follow the assigned Rigidbody’s rotation. **Target Relative Axes** makes Rotation torque follow its Rigidbody, or rotates the Aim Target about its own axes. Both default on. **Body Relative Offset** makes Teleport’s displacement follow the Rigidbody’s rotation, or the actuator Transform’s rotation if no Body exists; it defaults off (world offset). These directions are rotated, not scaled by a parent. A prefab under a rotated parent can therefore have different parent-local and body-relative directions. The existing C# `LocalSpace` properties and serialized settings remain compatible.

Movement uses physics collision response; teleport intentionally moves directly and can cross obstacles, as a teleport does in Unreal. Do not use teleport for collision-constrained walking. Action vector length, finite values, bounds, and discrete categories are validated before applying an entire batch. There is no built-in weapon/shooting actuator; game-specific actuators plug into the same interface.

## Dedicated training session

Enable **Dedicated Physics** on **gRPC Training Server** for Rigidbody actuators. Configure **Physics Delta Time** (default 0.02 seconds per substep) and **Physics Substeps** (default 1). A decision advances `deltaTime × substeps` seconds. Use a separate training session without independent gameplay or another manual physics controller.

The training batch acquires exclusive ownership of Unity's 3D physics clock at session start and restores the previous mode on close, stop, or startup failure. Each decision validates all environments first, applies all selected actions, applies held force/torque commands, and simulates each distinct physics scene once per substep. Observations and rewards for all environments are collected before same-step autoresets. Environments sharing a physics scene must also be spatially separated if cross-environment collisions are unwanted.

Completed, omitted, and NEXT_STEP reset-only agents' registered bodies are frozen while other agents advance. Reset restores initial body and external aim poses, linear/angular velocity, kinematic/sleep state, and clears held commands. Each Rigidbody must belong to one environment; agent children and external actuator Rigidbody targets are registered automatically. Background bodies remain part of their scene simulation; include episode-owned moving bodies beneath their agent. An invalid decision requires reset but retains the manual-clock lease, so automatic physics cannot resume while the trainer recovers.

Custom environments can implement optional `IPhasedScholaEnvironment` for these batch phases. Existing `IScholaEnvironment.Step` implementations still work with Dedicated Physics disabled. Rigidbody actuators require the phased/dedicated path. The built-in environments’ synchronous `Step` APIs (including single-environment `TrainingSession` calls) throw before applying actions when effective actuators require physics stepping; they do not simulate Unity’s shared clock implicitly. Custom physics actuators must expose their owned Body before initialization.

For exported-model Rigidbody gameplay, leave **Environment** empty, assign **Agents**, and enable **Physics Stepping** on **Policy Runner**. Environment mode uses synchronous `Step` and rejects Rigidbody actuators at startup; it remains available for Transform-only episode-aware inference. Decisions occur in FixedUpdate; **Frames Per Step** then counts fixed ticks. Movement and body torque remain held between decisions. Teleport and aim deltas execute once per decision. Stopping/disabling the runner clears its commands and releases ownership. A body cannot be driven by two runners or by training and inference simultaneously.

## PPO image models

SB3 and RLlib both support camera plus vector observations without flattening camera pixels into a vector MLP.

- Install `schola[sb3]` and use `schola unity train --timesteps 10000 --checkpoint ckpt/visual --export-onnx` after starting the Unity server. The Unity helper uses MultiInputPolicy with normalized-image CNN extraction. When combining movement/rotation and teleport, set teleport to **SB3 Continuous**. SB3 requires compatible action leaves.
- Install `schola[rllib]` and use the existing RLlib PPO launcher against the Unity GymService port. Its image connector preserves CHW camera dictionaries, flattens vector-only observations as before, and selects the versioned `ScholaPPOCatalog` CNN/vector encoder. Native mixed Box/MultiDiscrete actions are supported. Image models currently require feed-forward PPO; other algorithms and recurrent visual models are outside this feature.

Image checkpoints record `schola_image_encoder_version=1`, their observation schema, and catalog class so restore, evaluation, and ONNX export use the same encoder. Legacy vector checkpoints retain their existing flattened path. Exports preserve named sensor inputs and actuator outputs. Unity SentisPolicy accepts integer MultiDiscrete outputs and rejects invalid categories.

Native Apple Silicon training uses the universal macOS gRPC plugin merged in [PR #49](https://github.com/csc301-2026-f/11-AMD-Schola/pull/49). Native ARM64 Unity no longer needs Rosetta. This feature inherits that plugin from main.

## Validation

The package includes physics batch/reset/ownership tests, actuator/collision tests, raycast filtering tests, camera layout/resource tests, and Sentis MultiDiscrete tests. `Test/unity` includes short SB3 and RLlib PPO training, checkpoint reload, and ONNX numerical comparisons for image/vector policies. These short runs validate the learning/export pipeline; they do not establish task mastery.

Run headless EditMode tests with `-nographics`. Run the `Graphics` category separately in a graphics-enabled project with URP installed and `-ScholaRequireGraphics`; this flag turns unavailable graphics or URP into failures rather than skips. CI runs both and includes their results in `ci-ok`.

For the existing live integration host, set `SCHOLA_TEST_UNITY_PARITY=1` before invoking `AMD.Schola.Tests.Training.TrainingIntegrationHost.Run` in a dedicated graphics-enabled Editor. It creates Rigidbody agents with position/raycast/camera sensors and movement/rotation/teleport actuators, and enables dedicated physics. Optional `SCHOLA_TEST_UNITY_DISCRETE=1` selects native teleport for RLlib. Existing translate-only live fixtures remain the default. Do not run translate-only assertions against the parity host.

### Implementation verification (2026-12-07)

Unity 6000.3.24f1 on Apple Silicon after integrating main: 313 headless tests passed, including all native-gRPC tests. The two rendering tests ran separately. Both graphics tests passed on Metal, including Built-in and URP fresh-frame capture, CHW orientation, and state/resource cleanup. The fixed-tick runner tests check held movement across decision intervals, clearing commands on stop, single initialization, and duplicate-key selection. Dedicated training validates each agent once per decision and applies only its effective actuators.

The Python Unity suite passed 17 tests (16 optional live cases skipped without a configured host). Independent live-host runs then trained SB3 PPO for 128 steps and RLlib PPO for a 32-step batch using actual position/raycast/camera observations and Rigidbody movement/rotation/teleport. Both saved and restored checkpoints and exported ONNX. RLlib used native discrete teleport through the production ScholaEnvRunner. Both exports loaded into Unity Sentis: movement, rotation, and teleport matched Python/ONNX Runtime outputs to absolute tolerance 0.0001, and both drove real components through eight fixed ticks with decisions every three ticks. These are integration smoke runs, not trained navigation benchmarks.

The native plugin and Unix cleanup code are inherited unchanged from main; no temporary plugin overlay is required. CSharpier, package/metadata checks, and all 24 fast validator tests passed locally.
