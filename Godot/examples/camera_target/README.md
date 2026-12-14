# Camera target example

An agent turns to face a red ball that it can see only through its camera. It is built from the add-on's `ScholaCameraSensor` and a rotation actuator, with no custom sensor or actuator code.

No trained policy is committed, so train one before running the inference scene.

## Requirements

- Both native extensions, built as in the [Godot README](../../README.md#build-and-run). Training is supported on Windows x86_64, Linux x86_64 and macOS arm64.
- The Python environment from RaceTrack's [Set up Python](../race_track/README.md#set-up-python).
- A visible Godot window. In headless mode the camera reports a configuration error, and a minimized window draws no frames, so the image stays black.

## Train

From the repository root (on Windows, use `Godot\.venv\Scripts\python.exe`):

```sh
Godot/.venv/bin/python Godot/examples/camera_target/train.py --godot godot --smoke
```

- The script starts the training scene at a fixed 60 Hz, connects on port 8000 (`--port` changes it) and trains Stable-Baselines3 PPO with a CNN on the camera image for 100,000 steps (`--steps` changes it). The image is already in `[0, 1]`, so the CNN does not divide it by 255.
- `--smoke` first drives 300 steps and checks that every image is `[3, 64, 64]`, finite, in `[0, 1]` and not black, that turning moves the ball in and out of view, and that episodes end.
- A checkpoint is saved every 25,000 steps. The final policy is saved as `policies/camera_target.zip` and `policies/camera_target.onnx`, which the inference scene loads.

## Watch the policy

Open `res://examples/camera_target/scenes/camera_target_inference.tscn` and press **F6**. The ball moves every 3 seconds, and the stepper turns the agent with your policy's actions. No camera policy has been evaluated yet, so how well it tracks the ball depends on your training run. Without `policies/camera_target.onnx`, the stepper reports that the model cannot be read.

## Agent

- **Observation** `00000000:Camera`: a float32 `[3, 64, 64]` RGB image in `[0, 1]` from the `Agent/View` SubViewport. A `RemoteTransform3D` keeps the viewport's camera on the agent's body.
- **Action** `00000000:Rotation`: a yaw change of -10 to 10 degrees per step.
- **Reset:** the agent faces forward and the ball appears 4 m away, within ±30°.
- **Reward:** how directly the agent faces the ball, from -1 to 1. Episodes are truncated after 100 steps.
- **Camera timing:** the camera returns the most recently drawn frame, so an observation can lag the latest action by a varying delay, several steps can reuse one frame, and a reset observation can still show the previous episode. A render-synchronized option is future work.

## Files

| File                                   | Contents                                                                                  |
| -------------------------------------- | ----------------------------------------------------------------------------------------- |
| `scenes/camera_target.tscn`            | The room, the ball and the agent; the root is the `ScholaEnvironment`                     |
| `scenes/camera_target_train.tscn`      | The example with `ScholaTrainingConnector` for training from Python                       |
| `scenes/camera_target_inference.tscn`  | The example with `ScholaInferenceStepper` and a timer that moves the ball every 3 seconds |
| `scripts/camera_target_environment.gd` | Reset, ball placement and reward                                                          |
| `train.py`                             | Starts the training scene, checks the camera pipeline, trains PPO and exports ONNX        |
