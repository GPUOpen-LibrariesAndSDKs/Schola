# RaceTrack example

The production example: a car learns to drive a track with hills and jumps, and to steer around obstacles that it sees with a ray sensor. It trains through Schola's Python tools over gRPC and runs the exported ONNX policy in Godot with Python closed.

It starts from AMD's Unreal [RaceTrack example](https://github.com/GPUOpen-LibrariesAndSDKs/ScholaExamples/tree/main/Content/Examples/RaceTrack), retunes the course size, handling and start position for arcade driving, and adds hills, jumps and obstacles.

## Quick start: watch the trained policy

1. Build the runtime extension using the setup in the [Godot README](../../README.md#build-and-run). Watching needs only `scons -C Godot schola …`; the training extension is needed only for training.
2. Open `Godot/project.godot` in Godot 4.7.2.
3. Open `res://examples/race_track/scenes/race_track_inference.tscn` and press F6.

The car drives with the committed policy, `policies/race_track.onnx` (stored with Git LFS). Python is not needed.

![The inference scene in the Godot editor, with one ScholaInferenceStepper per policy](media/godot.png)

| Input                                                    | Action                                                                                                                                                     |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1, 2, 3, 4                                               | Switch all cars to the untrained, 350,000-step, 650,000-step or committed 800,000-step policy. While you drive, these choose the policy of the added cars. |
| R                                                        | Put the car back at the start, line the added cars up ahead of it, clear dropped obstacles and bring back removed map obstacles                            |
| H                                                        | Show or hide the rays                                                                                                                                      |
| + / -                                                    | Add an AI car at least 50 m ahead, at the first spot clear of obstacles and cars / remove the last one added (your car stays)                              |
| M                                                        | Drive yourself with W, A, S, D (S brakes, then reverses); press M again to hand back to the AI                                                             |
| Left-click the left, middle or right third of the screen | Drop an obstacle in that lane 50 m ahead of the car                                                                                                        |
| Right-click / Delete                                     | Remove any obstacle, including map ones / remove the last dropped obstacle                                                                                 |

![Manual driving after pressing M; the label at the top right shows the mode](media/manual_mode.png)

## Results

`demo_check.gd` scores each policy in the inference scene without Python:

- **Demo map:** from the start line until two laps or 120 seconds. Counts obstacle and wall contacts and reports laps, distance, average speed and drifting time.
- **Dropped obstacles:** 30 trials, 10 per lane, without the map's obstacles. The car starts 150 m before a trigger point; when it reaches it, an obstacle appears 50 m ahead. A trial passes when the car is 10 m past it without touching it or a wall, or leaving the track. Trial points keep the run-up and obstacle clear of the jumps.
- **Layouts:** 10 random obstacle layouts, 60 seconds each from the start line. A layout passes with no contact and at least 600 m driven.

A policy passes with a clean demo map (two laps, no contact, at least 50 km/h), at least 27 of 30 dodges and at least 8 of 10 layouts.

| Key | Policy                                 | Demo map            | Average speed | Drifting | Dodged   | Layouts  | Result |
| --- | -------------------------------------- | ------------------- | ------------- | -------- | -------- | -------- | ------ |
| 1   | `policies/race_track_untrained.onnx`   | 61 m, no lap        | 2 km/h        | 0 s      | 0 of 30  | 0 of 10  | Fail   |
| 2   | `policies/race_track_350k_steps.onnx`  | 2 laps, 20 contacts | 78 km/h       | 0 s      | 16 of 30 | 0 of 10  | Fail   |
| 3   | `policies/race_track_650k_steps.onnx`  | 2 laps, no contact  | 81 km/h       | 18 s     | 18 of 30 | 0 of 10  | Fail   |
| 4   | `policies/race_track.onnx` (committed) | 2 laps, no contact  | 58 km/h       | 69 s     | 30 of 30 | 10 of 10 | Pass   |

The untrained policy barely moves, so it never reaches the drop points.

| Key 1: untrained                                                         | Key 3: 650,000 steps                                                 | Key 4: committed policy                                                           |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| ![The untrained policy at 7 km/h with 1% gas](media/untrained_model.png) | ![The 650,000-step policy at 84 km/h on a bend](media/inference.png) | ![The committed policy steering around an obstacle](media/avoiding_obstacles.png) |

- **Committed policy:** a bigger network than keys 1-3 (two hidden layers of 256 units instead of 64) that reads all 25 rays and the RoadAhead sensor. It is the only one that passes, and it also passes every trial and layout of the held-out set.
- **Key 3:** trained from scratch for 350,000 steps, then 300,000 more with `--resume` after touching an obstacle began ending episodes and the drift bonus rose to 0.5. It is faster on the demo map it trained on, but misses 12 of 30 dropped obstacles and completes no random layout.

Physics runs at a fixed 60 Hz so runs are repeatable; exact measurements can vary across builds and platforms. The November 26 Windows rerun confirmed the baseline's 61 m and the committed policy's 2 clean laps, 58 km/h, 30 of 30 dodges and 10 of 10 layouts, with 67.9 seconds of drifting ([verification record](../../docs/verification.md)). Reproduce it from the repository root:

```sh
godot --headless --path Godot --fixed-fps 60 -s res://examples/race_track/demo_check.gd -- res://examples/race_track/policies/race_track_untrained.onnx res://examples/race_track/policies/race_track_350k_steps.onnx res://examples/race_track/policies/race_track_650k_steps.onnx res://examples/race_track/policies/race_track.onnx
```

Pass any ONNX paths after `--` to score other policies; passing policies rank first, then by safety, demo-map distance and drifting time. `--held-out` uses trial points and layout seeds never used to pick checkpoints, and requires every trial and layout to pass. In CI, `tests/integration/race_track_inference_test.gd` checks that the inference scene uses the committed policy and drives the car with a Schola-exported stand-in policy.

## Train your own policy

Training is supported on Windows x86_64, Linux x86_64 and macOS arm64, and needs both native extensions.

### Set up Python

From the repository root, with Python 3.12:

```sh
# Linux or macOS
uv venv --python 3.12 Godot/.venv
uv pip install --python Godot/.venv/bin/python -e 'Resources/python[sb3]'
godot --headless --path Godot --import
```

```powershell
# Windows
uv venv --python 3.12 Godot\.venv
uv pip install --python Godot\.venv\Scripts\python.exe -e "Resources/python[sb3]"
godot --headless --path Godot --import
```

On Windows, replace `Godot/.venv/bin/python` below with `Godot\.venv\Scripts\python.exe`.

### Train and export

```sh
Godot/.venv/bin/python Godot/examples/race_track/train.py --godot godot --headless --steps 100000
```

The script launches the training scene, connects on localhost port 8000 and trains Stable-Baselines3 PPO. Each action advances one physics frame at 60 Hz.

- **PPO settings:** 1,024 steps per Godot process per update, batches of 128, `gamma` 0.99, `gae_lambda` 0.98 (so a crash still counts against the steering a second earlier), learning rate 1e-4. `--resume` uses the same settings.
- **Random layouts:** each episode starts at a random point with a new obstacle layout, so the policy reacts to its sensors instead of memorizing the map. One episode in five uses the demo map instead (`demo_map_share`). Turn off `random_obstacles` on the environment to train on the fixed map. See [Track and car](#track-and-car) for the layout rules.
- **Test drives:** every 100,000 steps and at the end, another Godot copy on the next port drives the current policy without random actions for five 50-second episodes: the demo map, then four fixed layouts (seeds `test_drive_layout_seed` to `test_drive_layout_seed` + 3, 0 by default). The score is their average training reward, so a drifting policy can beat one that drives slightly farther. Each drive prints the metres driven and drift time.
- **Saving:** only a policy that beats the best score is saved, as `policies/race_track.zip` and `policies/race_track.onnx`, so you can stop at any time. Before each test drive the current policy is also saved as `race_track_latest.zip` and `race_track_latest.onnx`, and as `policies/checkpoints/race_track_<steps>.onnx` for scoring with `demo_check.gd`.

Saving replaces the committed `race_track.onnx`; `git restore Godot/examples/race_track/policies/race_track.onnx` brings it back. The script closes its Godot processes when training finishes or fails. Watch the result with the [Quick start](#quick-start-watch-the-trained-policy) scene or score it as in [Results](#results).

Options:

- `--envs N`: train N Godot processes on ports 8000 to 8000 + N - 1; test drives use the next port.
- `--port N`: start the ports at N instead of 8000.
- `--godot PATH`: the Godot executable, when it is not on PATH as `godot`.
- Omit `--headless` to watch; each test drive opens its own window.
- `--attach`: train a scene you started yourself. Test drives still launch Godot, so `--godot` is still needed.

### Continue training

```sh
Godot/.venv/bin/python Godot/examples/race_track/train.py --godot godot --headless --resume --steps 300000
```

`--steps` counts additional steps. `--resume latest` continues from `race_track_latest.zip` instead of the best policy. The saved policy is test-driven first, and a new one replaces it only if it scores higher. Resuming needs `race_track.zip` from your own run; only the ONNX model is committed.

### Train from the editor

Open `race_track_train.tscn` and press F6. Its `EditorTrainer` node starts `train.py --attach` with the Python in `Godot/.venv`, `.venv` or `venv` at the repository root, or `python` on PATH, and adds `--resume` when `policies/race_track.zip` exists. Set the step count in its `steps` property (100,000 by default). Python's output appears in the Output panel, and closing the game window stops Python.

- The bottom-right chart shows the smoothed average reward per second, one point every 256 steps. It also rises while the car speeds up at the start of each run, so it shows learning only over longer runs. It is hidden during test drives.
- The scene runs at normal game speed, about 55 steps per second, several times slower than `--headless`. The connector waits up to 300 seconds (`step_timeout_sec`) for Python's next step, long enough for a test drive in its own window.

### Train three cars together

Multi-agent training uses Schola's RLlib trainer, which runs on Windows x86_64, Linux x86_64 and macOS arm64. Install RLlib in the same Python environment:

```sh
uv pip install --python Godot/.venv/bin/python -e 'Resources/python[sb3,rllib]'
git lfs pull
```

Open one of these scenes and press F6. Port 8000 must be free. The window does not respond for about 30 seconds while Python starts; close it to stop training. These scenes do not save a model.

- `race_track_multi_agent_train.tscn` trains from scratch.
- `race_track_multi_agent_pretrained.tscn` starts from the weights of the single-car `policies/race_track.onnx`, so the cars already drive well.

The three cars share one `ScholaEnvironment` and `agent_type`, so they train one shared policy, each with its own observations, actions and reward. A car that crashes leaves the track until all three have finished. To add a car, duplicate `Car3` under `RaceTrackEnvironment` and give its `Agent` a new `agent_id`; the number of cars is fixed when training starts.

![Three cars training together, with each car's reward and speed at the top left and the reward chart at the bottom right](media/multi_training.png)

## Checks

A short training run checks the whole Python pipeline: 600 gRPC steps with finite observations and rewards, acceleration and episode autoreset, then a short PPO update, a test drive and an ONNX export. It does not show that the policy can finish a lap.

```sh
Godot/.venv/bin/python Godot/examples/race_track/train.py --godot godot --headless --smoke --steps 1024
```

A deterministic handling check drives the keyboard demo for 360 native steps. It checks observation shapes, acceleration, turning, upright stability and vehicle motion, brake-triggered drift, and that reset clears velocity and all controls.

```sh
godot --headless --path Godot --fixed-fps 60 res://examples/race_track/scenes/component_demo.tscn -- --race-track-smoke
```

The integration tests `race_track_inference_test.gd`, `race_track_training_scene_test.gd`, `race_track_multi_agent_test.gd` and `vehicle_components_test.gd` in `Godot/tests/integration/` cover the inference scene, the training scene's configuration and spaces, the three-car scenes, and the reusable sensors and actuator. The training-scene and three-car suites need the training extension and are skipped without it.

## Troubleshooting

| Symptom                                                                                       | Fix                                                                                                                                                                                                                                           |
| --------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Cannot get class 'ScholaTrainingConnector'` or `'ScholaInferenceStepper'` when a scene opens | The native extensions are missing or out of date. Rebuild both with the default SCons target in the [Godot README](../../README.md#build-and-run). `ScholaTrainingConnector` comes from the training extension, which needs the gRPC package. |
| `train.py` cannot find Godot                                                                  | Pass `--godot` with the full path. On Windows, use the `_console.exe` build so Godot's output appears in the terminal.                                                                                                                        |
| `train.py` cannot connect, or the port is in use                                              | Another process holds port 8000 or 8001. Pass `--port` with a free port; test drives use the next one.                                                                                                                                        |
| `ScholaTrainingConnector: ...` error after 45 seconds                                         | Godot waited `start_timeout_sec` (45 s by default) for Python. Start the scene through `train.py`, or press F6 on `race_track_train.tscn` and check the Output panel for Python errors.                                                       |
| The policy cannot load, and `policies/race_track.onnx` is a small text file                   | The Git LFS file was not downloaded. Run `git lfs install` and `git lfs pull` from the repository root.                                                                                                                                       |
| The inference scene reports `inference_failed`, or the spaces do not match                    | The model was trained for a different layout. Renaming, reordering or reconfiguring the Track, Velocity, Rays or Controls components, or changing the look-ahead distance, needs a newly trained policy.                                      |
| `--resume` cannot find `race_track.zip`                                                       | Only the ONNX model is committed. Train once without `--resume` first.                                                                                                                                                                        |

## Reference

### Spaces

|             | Space                                                                                                                   |
| ----------- | ----------------------------------------------------------------------------------------------------------------------- |
| Observation | Dict: `00000000:Track` → Box(6), `00000001:Velocity` → Box(3), `00000002:Rays` → Box(75), `00000003:RoadAhead` → Box(3) |
| Action      | Dict: `00000000:Controls` → Box(2), bounded [-1, 1]                                                                     |

**Observation**, in the car's own frame, ordered forward, right, up:

1. The track centre point 10 m ahead of the closest point, divided by 5 m (values 1-3). Looking ahead lets the car brake for corners; with only the closest point, it reached the hairpin too late and got stuck on its wall.
2. The track direction at that point (values 4-6).
3. The car's velocity, divided by 2 m/s (values 7-9).
4. 25 rays (values 10-84). For each ray: whether it hit an obstacle, whether it hit anything, and the hit distance as a fraction of 30 m (0 when nothing is hit). On screen, rays are green where they hit and red where they don't.
5. For each lane (left, middle, right), the distance along the road to the next obstacle divided by 60 m, or 1 when the lane is clear for 60 m (values 85-87).

Track values are bounded to [-100000, 100000], velocity is unbounded, and ray and road-ahead values are in [0, 1].

**Action:** steering (positive turns right) and pedals (throttle when positive, brake when negative), both in [-1, 1] and smoothed before reaching the car. Speed-sensitive steering limits abrupt high-speed turns.

**Compatibility:** these Dict spaces replace AMD's flat Box spaces, so AMD's Unreal policies do not work here, and neither do policies trained before the Rays sensor. Renaming, reordering or reconfiguring components, or changing the look-ahead distance, needs a newly trained policy. The policies on keys 1-3 were trained with nine rays 15° apart and no RoadAhead sensor; every third of today's 25 rays matches one of those nine, so each model was converted with a step that passes only those rays and an unused RoadAhead input. They drive exactly as before.

### How the agent is composed

The agent's child components, in order:

1. **Track** (`ScholaPathSensor3D`): six track-relative floats sampled 10 m ahead, from a reusable sensor for any `Path3D`. The direction sample spans up to one metre, capped at a quarter of the curve length on closed paths.
2. **Velocity** (`ScholaVelocitySensor3D`): three velocity floats.
3. **Rays** (`ScholaRayCastSensor3D`): 25 rays from the front bumper, one every 5° across 120°, 30 m long. Like a driver's eyes, they see only in straight lines, so obstacles behind a bend stay hidden until the car is in it; on average an obstacle is first seen about 27 m ahead.
4. **RoadAhead** (`RaceTrackRoadAheadSensor`): the per-lane distance to the next obstacle. It follows the road around bends and over hills, which the rays cannot, so the car can plan about 2.4 s ahead at 90 km/h. It reads every visible, solid node in the `obstacle` group, so it sees dropped obstacles and ignores removed ones.
5. **Controls** (`RaceTrackControls`): two actions through the reusable `ScholaVehicleActuator3D`, with the original steering, throttle and brake gain and smoothing. It also keeps the last action for the action display.

The agent script only handles placement and reset. It has no `_observe` or `_act` overrides, so the native adapter dispatches the child components.

### Episode and reward

- **Reset:** the car returns to its start and stops. In training it starts at a random point at least 30 m before the next obstacle, so every part of the track gets practice. Test drives (`--race-track-test-drive`) and the inference scene start at the start line.
- **Terminated** (reward -10): the car is `maximum_track_distance` or more from the track centre, tilted more than `maximum_tilt_degrees`, touching an obstacle while `terminate_on_obstacle` is on, or stalled: in training, two seconds without forward progress, so a car stuck at an obstacle resets. With contact monitoring on, touching a wall also counts as off the track, so a car turned sideways against a wall cannot sit there. The training scene uses 4.5 m (touching a wall ends the episode) and 60° (hills and jumps don't), turns `terminate_on_obstacle` on and enables contact monitoring, so touching an obstacle ends the episode at once.
- **Truncated:** in training, after 3000 steps (50 simulated seconds).
- **Reward on other steps:** `0.01 * exp(-(distance from centre / 5 m)^2)` plus the metres moved along the track, multiplied by `1 + drift_bonus * drift amount`. With `drift_bonus` 0.5 and a drift amount from 0 to 1, drifting pays up to 50% more per metre, but only while moving forward. Each step's info reports `progress` and `drift`, which `train.py` prints for test drives. Progress wraps at the start/finish line, so finishing a lap is not penalized.

AMD's Blueprint updates its stored track distance before computing progress, so its progress reward is always 0; this example rewards progress instead.

### Track and car

- **Course:** 90% of the original control points and handles, so a lap is about 905 m; the road stays 10 m wide and the loop ends at its start, on the centreline.
- **Elevation:** a flat start straight; a 6 m hill cresting at 203 m; back to ground level at 252 m; an embankment 4 m up from 314 m to 494 m, including the hairpin; a long curving descent to ground level by 587 m; and a 3 m hill cresting at 803 m. The steepest slope is about 12°, and the road has collision.
- **Jumps:** two yellow ramps, 1.4 m tall and 6 m long, at 196 m (on the 6 m hill) and 600 m. At 22 m/s the car is in the air for about 1 s. They are listed in the Track node's `jumps` property.
- **Map obstacles:** five orange blocks, 2.5 m wide and 1 m tall, blocking one half or the middle of the road at 325, 350, 475, 685 and 788 m. They are listed as (distance along the track, sideways offset to the left) in the Track node's `obstacles` property, and are in the `obstacle` group. The inference scene uses this map; training replaces it with a random layout.
- **Random layouts:** one in five has 0-2 obstacles, almost half have 3-8 single obstacles, and the rest have up to 12, sometimes with clusters of two to four gates 20-26 m apart. Each gate blocks two of the three lanes and the open lane switches sides, so the car must slow to about 40 km/h. Obstacles stay at least 25 m apart outside clusters, out of the first 45 m and last 15 m of the lap, and clear of the 30 m before and 45 m after each jump.
- **Walls:** 1.2 m tall and 0.5 m thick on both edges, sampled every 1.5 m with overlapping collision boxes.
- **Car:** 900 kg, short body, low centre of mass, damped suspension, grounded lateral grip and speed-dependent downforce. Roll is locked; pitch is free so the car follows hills and jumps. The collision box sits 0.2 m above the visible body so it doesn't scrape at the bottom of slopes. Banked tracks, loops and realistic aerial rotation are not modelled.
- **Handling:** steering is limited to 28° and drops to 25% at 18 m/s. Engine force fades toward a 28 m/s top speed, and braking still works there. `arcade_vehicle.gd` owns grounded grip; the reusable actuator owns controls and the optional speed-sensitive steering and engine limit, which are off by default in other scenes.

### Keyboard demo

Open `res://examples/race_track/scenes/component_demo.tscn` and press F6. W throttles, S brakes, A and D steer, and R resets. This is a keyboard controller through `ScholaTrainingHost`, not a trained policy. The HUD shows native host steps, speed, track observations, velocity and reward. Off-track, tilt, stall and step-limit endings are off, so press R to reset.

Above 7 m/s (about 25 km/h), tap S while turning to start a drift; release the brake and keep steering to hold it. Straighten for 0.25 s or slow below 4.5 m/s to regain grip. While drifting, rear grip and lateral stabilization ease and a yaw assist (up to 2 rad/s) helps the turn. The HUD shows the drift amount, and dust puffs appear behind sliding rear tires. Drift settings are on the car's `arcade_vehicle.gd` script, and policy actions trigger drifts too.

### Action display

The training and inference scenes show the agent's latest action in the bottom-left corner: a steering wheel and brake and gas pedals. It shows the action the model chose, before smoothing. During training, PPO's random exploration makes them jump between steps; in the inference scene the trained policy moves them smoothly.

### Files

| File                                                                                                    | Contents                                                                                              | AMD's equivalent                |
| ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------- |
| `scenes/race_track.tscn`                                                                                | Ground, sky and sun, track curve, road, embankment and obstacle positions                             | The track and road in each map  |
| `scenes/car.tscn`                                                                                       | The car, its wheels and camera, and its `ScholaAgent`                                                 | `RaceTrackAgent`, a `SportsCar` |
| `scenes/race_track_train.tscn`                                                                          | Track, a `ScholaEnvironment` with the car, and `ScholaTrainingConnector`                              | `Maps/RaceTrackTrain`           |
| `scenes/race_track_inference.tscn`                                                                      | Track, car and `ScholaInferenceStepper`                                                               | `Maps/RaceTrackInference`       |
| `scenes/race_track_multi_agent_train.tscn`, `scenes/race_track_multi_agent_pretrained.tscn`             | Three cars in one `ScholaEnvironment`, from scratch or from the committed policy                      | None                            |
| `scenes/component_demo.tscn`, `scripts/component_demo.gd`                                               | Keyboard controller and live component HUD                                                            | Local inspection                |
| `scenes/action_display.tscn`, `scripts/action_display.gd`                                               | On-screen steering wheel, pedals and speed                                                            | None                            |
| `scripts/race_track_agent.gd`                                                                           | Placement and reset of the composed agent                                                             | `RaceTrackAgent`                |
| `scripts/race_track_environment.gd`                                                                     | Reset, reward and episode end                                                                         | `RaceTrackEnvironment`          |
| `scripts/race_track_controls.gd`                                                                        | The car's vehicle actuator, which keeps the last action                                               | None                            |
| `scripts/road_ahead_sensor.gd`                                                                          | Distance to the next obstacle in each lane                                                            | None                            |
| `scripts/track.gd`                                                                                      | Track distance, closest centre point, direction, start positions, walls, obstacles and random layouts | `RaceTrackSpline`               |
| `scripts/arcade_vehicle.gd`                                                                             | Grounded grip, downforce and drift                                                                    | None                            |
| `scripts/brake_lights.gd`                                                                               | Brake lights                                                                                          | None                            |
| `scripts/model_switcher.gd`                                                                             | Keys 1-4 and R in the inference scene                                                                 | None                            |
| `scripts/manual_driver.gd`                                                                              | Manual driving after M                                                                                | None                            |
| `scripts/car_spawner.gd`                                                                                | + and - in the inference scene                                                                        | None                            |
| `scripts/obstacle_dropper.gd`                                                                           | Dropping and removing obstacles with the mouse                                                        | None                            |
| `scripts/reward_chart.gd`                                                                               | The training scenes' reward chart                                                                     | None                            |
| `scripts/race_track_hud.gd`, `scenes/hud_panel.tres`                                                    | Panel style, colours and title shared by the on-screen panels                                         | None                            |
| `scripts/editor_trainer.gd`                                                                             | Starts `train.py` when the training scene runs from the editor                                        | None                            |
| `scripts/multi_agent_environment.gd`, `scripts/multi_agent_trainer.gd`, `scripts/multi_agent_status.gd` | Per-car rewards and endings, editor training and on-screen rewards of the three-car scenes            | None                            |
| `demo_check.gd`                                                                                         | Python-free policy scoring                                                                            | None                            |
| `train.py`                                                                                              | PPO training, test drives, best-policy saving and ONNX export                                         | None                            |
| `train_multi_agent.py`                                                                                  | Starts Schola's RLlib trainer for the three-car scenes                                                | None                            |
| `../../addons/schola/components/path_sensor_3d.gd`                                                      | Track-relative observation component                                                                  | Track features                  |
