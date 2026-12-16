# Install, train, export, and adapt Schola

Import **Training Demo** to use the training and ONNX inference scenes. Both scenes use Schola observations and actions. The training scene connects to Python PPO, and the inference scene runs an exported policy in Unity.

## Requirements

- Unity **6000.3.24f1** (Unity 6.3); a new **3D Built-In Render Pipeline** project is the baseline. URP/HDRP users must supply compatible materials.
- Git for cloning/Git installation. Python **3.10–3.12** for training/export only.
- Package Manager resolves `com.unity.ai.inference` **2.6.1** and the declared test framework dependency. No Unreal installation is needed. Editor training uses the bundled native gRPC plugin for Windows x64, Linux x64, and macOS x64/ARM64; ONNX inference does not require that training plugin.
- CPU inference is the default; no GPU is required. See [validation.md](validation.md) for tested results and remaining limits.

## Install and import

Clone the repository, then open **Window > Package Management > Package Manager > + > Install package from disk** and choose `Unity/com.amd.schola/package.json`. Keep the checkout in place: disk installs reference it directly. Do not also copy the package into Assets.

Alternatively, use **Install package from git URL**:

```text
https://github.com/csc301-2026-f/11-AMD-Schola.git?path=/Unity/com.amd.schola
```

For repeatable installations, append `#<commit-sha>` after the package path.

Select **AMD Schola 0.1.0**, expand **Samples**, and import **Training Demo**. It appears under `Assets/Samples/AMD Schola/0.1.0/`. Wait for compilation. Imported samples are editable copies; back up customizations before reimporting.

## 1. Check installation with the bundled policy

Open `Training Demo/Scenes/ScholaInferenceDemo.unity` and press Play. The bundled ONNX policy moves the blue cube toward the orange sphere. The overlay announces arrival and stops the policy runner. Stop Play Mode before opening the training scene.

## 2. Train and export

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e "./Resources/python[sb3]"
```

Use your installed Python 3.10–3.12 executable if the Windows `py` launcher is unavailable. If activation is restricted, invoke `.venv/Scripts/python.exe` and `.venv/Scripts/schola.exe` directly.

On macOS/Linux, create the environment using your installed Python 3.10–3.12:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e "./Resources/python[sb3]"
.venv/bin/schola unity train --port 8000 --seed 0 --timesteps 10000 --checkpoint ckpt/unity_ppo --export-onnx
```

Run the final command after entering Play Mode. For automatic **Run Script On Play**,
set **Custom Python Path** to the absolute `.venv/bin/python` path. **System PATH
Python Env** uses `python3` on macOS/Linux and `python` on Windows; an Editor
opened from a desktop launcher may have a different PATH from your terminal.
The bundled universal macOS plugin supports native Apple Silicon Unity. Restart
the Editor after updating native plugins.

Open `Training Demo/Scenes/ScholaTrainingDemo.unity`. Enable **Run In Background** in Player settings, wait for compilation to finish, then enter Play Mode. The scene waits for Python actions. Run:

```powershell
schola unity train --port 8000 --seed 0 --timesteps 10000 --checkpoint ckpt/unity_ppo --export-onnx
```

The cube receives bounded actions in `[-0.1, 0.1]` on each axis. Progress earns reward; arrival within 0.2 units terminates the episode; 128 steps truncate it. Reset restores the starting poses. The scene can move quickly because each training request advances a synchronous environment step, not a physics interval.

On normal completion expect `ckpt/unity_ppo.zip` (SB3 checkpoint) and `ckpt/unity_ppo.onnx` (Unity inference model), plus terminal save/export messages. PPO completes 128-step rollouts, so actual timesteps can exceed the requested total. A short run verifies the pipeline; learning quality is not guaranteed. Allow training to finish before stopping Play Mode. Ctrl+C interrupts training and is not a checkpoint-save guarantee.

See [training.md](training.md) for the gRPC connection, reset semantics, ports, and supported spaces.

## 3. Run ONNX with Python closed

Stop training and Play Mode, then open `Training Demo/Scenes/ScholaInferenceDemo.unity`. It contains a **Policy Runner**, the agent, and a bundled model. It has no gRPC Training Server. Press Play: the CPU policy drives the cube toward the sphere; the status overlay and Console announce arrival and stop the runner. Stop/re-enter Play Mode to restart.

To use your own training output:

1. Stop Play Mode. Copy `ckpt/unity_ppo.onnx` into a project Assets folder and wait for Unity to import it.
2. Select **Schola Training Environment**, locate **Policy Runner**, and replace **Model** with the imported ONNX asset. Keep **Backend = CPU** and **Agents = Agent's ScholaAgent**.
3. Close the Python process and press Play. Confirm movement and no model/shape errors. A poorly trained policy may not reach the target; this is different from an import or execution error.

The `.zip` checkpoint cannot be assigned as a Unity model. Model inputs must match `agent_position` and `target_position` (three floats each), with a three-float output named `translate`. The inference scene uses the same finite action bounds as training. See the sample's `Models/README.md` for bundled-model provenance and regeneration.

Rebuild training/inference scenes with **Tools > Schola > Create Training Demo Scene** or **Create Inference Demo Scene**. The inference builder loads the model from the imported sample's Models folder.

## Adapt to your project

Duplicate the appropriate scene before editing. Replace Agent's visual or wire your own object:

| Component | Required wiring |
| --- | --- |
| Agent Position Sensor | Observation Key `agent_position`; reads world position |
| Target Position Sensor | Observation Key `target_position`; reads world position |
| Schola Agent | Sensors: agent then target; Actuators: agent's Translate Actuator |
| Translate Actuator | Action Key `translate`; Max Displacement `0.1` for training/inference |
| Single Agent Environment | Agent reference (or a lone child `ScholaAgent`); Training Demo Task beneath the environment supplies reward and episode status |
| Training Demo Task | Agent and Target transforms; customize progress reward, arrival distance, and maximum steps here |
| gRPC Training Server | Training scene only; environment on the same object; port `8000` |
| Policy Runner | Inference scene only; agent list and matching ONNX model; CPU backend |


Keep keys unique and preserve input/output shapes when reusing a model. Adding sensors, changing action dimensions, or changing the task requires a matching policy and usually retraining.

### Custom sensors and actuators

The agent's Sensors and Actuators lists accept any MonoBehaviour that implements `ISensor` or `IActuator`, so you can add your own without changing `ScholaAgent`.

- A sensor provides an `ObservationKey`, an observation `Space`, and a `Point` for each step.
- An actuator provides an `ActionKey`, an action `Space`, `ValidateAction`, and `TakeAction`.
- `ValidateAction` must throw `ArgumentException` for a bad payload and must not change the scene. The agent validates every actuator before any of them acts, so one bad payload moves nothing.
- Keys must be non-blank. A blank key throws `InvalidOperationException` that names the component. If two components share a key, the agent logs a warning and the last one in the list wins.
- Each agent calls `Init()` before its spaces are read, which initialises all sensors and actuators. The agent logs a warning if it has no sensors or no actuators.

```csharp
using AMD.Schola;
using UnityEngine;

public sealed class HealthSensor : MonoBehaviour, ISensor
{
    [SerializeField] float m_Health = 100f;

    public string ObservationKey => "health";

    public void InitSensor() { }

    public Space GetObservationSpace()
    {
        var space = new BoxSpace();
        space.Dimensions.Add(new BoxSpaceDimension(0f, 100f));
        return space;
    }

    public Point CollectObservations() => new BoxPoint { Values = { m_Health } };
}
```

Drag the component or its GameObject into the agent's **Sensors** or **Actuators** list. If you drop a GameObject that has exactly one matching sensor (or actuator) component, the list replaces it with that component automatically. If the GameObject has several, the list keeps the GameObject and logs a warning, so drag the specific component from its Inspector header instead. The `ScholaAgent` Inspector also shows inline key/type diagnostics and provides **Auto-Populate** buttons. A component in the wrong list logs a warning in the Editor and throws when the agent runs.

`PositionSensor` and `TranslateActuator` have a `Coordinates` option. `World` (the default) uses `transform.position`. `Local` uses `transform.localPosition`, which is relative to the parent. When you place several copies of an environment prefab in a grid, use `Local` so each copy sees and moves relative to its own root rather than the scene origin.

Only one controller may send actions to an agent. Disable the gRPC Training Server when using Policy Runner. Transform movement does not provide collision response or advance Rigidbody physics. For physics tasks, use the Movement or Rotation Actuator with **Dedicated Physics** on the gRPC Training Server, as described in [sensors-and-actuators.md](sensors-and-actuators.md). Changing only the render mesh preserves the observation/action contract; changing units, bounds, coordinate conventions, rewards, or reset logic changes the learning problem.

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| Sample missing | Import Training Demo under AMD Schola's Samples; refresh a cached Git package revision if necessary. |
| Scripts from an older sample | Back up customizations and reimport; package updates do not update Assets copies. |
| Pink materials | Use Built-In for the baseline or assign pipeline-compatible materials. |
| Connection timeout | Enter Play Mode first, enable Run In Background, match `--port` to the gRPC Training Server's port, and check Console. If the Console reports that the gRPC library failed to load, restart the Editor so it reloads the native plugin. |
| Port in use | Stop the other trainer/scene, or change the server port and matching CLI argument. |
| PPO rejects action bounds | Set Max Displacement above zero; the training sample uses 0.1. |
| No model / incompatible model | Assign an ONNX ModelAsset; check keys, shapes, bounds, and exported policy compatibility. |
| Double movement | Keep only one action driver active for the agent. |
| No arrival after training | Inspect reward/episode configuration and train longer; model execution alone does not prove convergence. |
| Changes disappear after Play | Expected Unity behavior; make persistent edits outside Play Mode. |

For package/sample test execution, scene regeneration, and verification evidence see [validation.md](validation.md).

For a more involved task with randomized episodes and a danger zone, follow the [Danger Zone guide](danger-zone.md).
