# Verification of the Godot plugin

What the Godot port of Schola was checked to do, how to repeat each check, and what is still unverified. Rerun these checks before a release and after changing the native extension, the training protocol, or the examples.

Last checked on December 6, 2026, before the plugin was contributed to this repository. Local checks used Windows 11 x86_64, MSVC 2022 (14.44), Godot 4.7.2, Python 3.12, Ray 2.54.1, and the repository's pinned native dependencies.

## Summary

| Area                                         | Result                                                                                                                                       |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Native C++ and Godot integration tests       | All passed locally; the checked revision passed CI                                                                                           |
| Camera capture with rendering                | Passed on Compatibility, Mobile, and Forward+ renderers on Windows                                                                           |
| Training with RLlib and Stable-Baselines3    | Both trainers connected, trained, and exited cleanly, including 2 Godot processes in parallel                                                |
| Agents joining and leaving during an episode | Trained with RLlib. The respawn example avoids an RLlib bug with same-step respawns, described under [Known limitations](#known-limitations) |
| Learning                                     | RLlib policies reach their goals. The committed RaceTrack policy passes its evaluator and the untrained baseline fails                       |
| Policies running in the game without Python  | RLlib and SB3 policies were trained, exported to ONNX, and played back natively                                                              |
| Packaging                                    | Windows x86_64, Linux x86_64, and macOS arm64 packages built and loaded in a clean project in CI                                             |

## Workflows

| Workflow                                                           | How it is verified                                                                                                     |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Configure environments, agents, and spaces in the Inspector        | Integration tests for space resources, configuration warnings, and agent identity; CI                                  |
| Define spaces and episode logic in GDScript                        | Code-defined spaces integration tests |
| Build observations and actions from reusable sensors and actuators | Component integration tests, including camera, ray, and vehicle components                                             |
| Step an environment by hand without Python                         | Manual environment example and its integration tests (keyboard stepping, seeds, invalid input)                         |
| Watch training in the editor monitor                               | Monitor and dock UI integration tests; no rendered screenshot check                                                    |
| Train one agent with SB3                                           | RaceTrack trainer check                                                                                                |
| Train in parallel Godot processes                                  | RaceTrack trainer check with 2 processes                                                                               |
| Train several agent types with RLlib                               | Number-line trainer check, with and without observation stacking                                                       |
| Train a population that changes during the episode                 | Respawn trainer check and the dynamic-population sampler test                                                          |
| Export a trained policy and run it in the game                     | RLlib and SB3 export and playback checks; RaceTrack evaluator                                                          |
| Run a camera-driven policy                                         | Rendered camera inference test                                                                                         |
| Ship a game without Python or the training add-on                  | Checked by hand with exported Windows games; not rerun here |
| Install from a release ZIP                                         | CI loads every package in a clean project; installing the bundled Python wheel and training from it was not rerun here |

## Automated tests

The CI run for the checked revision passed its required gate. It ran the native and Godot integration suites on Windows, built the 3 platform packages, loaded each in a clean project, and uploaded them as artifacts. The respawn suite was added after that run and was run locally.

| Local check                                                    | Result                                                                             |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Runtime and training debug extensions, `integration_tests=yes` | Both built                                                                         |
| Catch2 core                                                    | 139 cases, 1,780 assertions passed                                                 |
| Catch2 inference                                               | 43 cases, 780 assertions passed                                                    |
| Catch2 transport                                               | 23 cases, 241 assertions passed                                                    |
| GdUnit4 integration, headless                                  | 391 cases across 29 suites: 382 passed, 9 skipped, no failures, errors, or orphans |
| GdUnit4 camera suites, rendered                                | 10 of 10 passed on each of `gl_compatibility`, `mobile`, and `forward_plus`        |
| Dependency installer and build-target Python tests             | 21 tests passed                                                                    |

The 9 headless skips need a rendering display: 7 camera-capture cases, 1 native color/depth render case, and 1 camera-driven inference case. The rendered run covers them. Run the checks from a Visual Studio developer shell at the repository root, with `godot` set to the Godot 4.7.2 console executable:

```powershell
python Godot/tools/setup_grpc.py
scons -C Godot platform=windows target=template_debug integration_tests=yes -j8
scons -C Godot unit_tests inference_tests transport_tests platform=windows target=template_debug integration_tests=yes -j8
./Godot/build/tests/schola_core_tests.exe
./Godot/build/tests/schola_inference_tests.exe
./Godot/build/tests/schola_transport_tests.exe
python -m unittest discover -s Godot/tools -p 'test_*.py'
godot --headless --path Godot --import
godot --headless --path Godot -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd --ignoreHeadlessMode -a res://tests/integration
```

Run the rendered camera suites without `--headless`, once per renderer (`gl_compatibility`, `mobile`, `forward_plus`):

```powershell
godot --path Godot --rendering-method gl_compatibility -s res://addons/gdUnit4/bin/GdUnitCmdTool.gd -a res://tests/integration/camera_capture_test.gd -a res://tests/integration/camera_render_test.gd -a res://tests/integration/camera_target_inference_test.gd
```

The tests need a writable temporary directory, writable Godot user-data storage, and localhost sockets for the gRPC tests.

## Edge cases covered by tests

The suites check these failure and boundary cases. The files that test each group are in parentheses.

- Connection and session failures (`tests/transport/grpc_connector_test.cpp`, `tests/unit/connector_loop_test.cpp`, `training_connector_test.gd`): Python never connecting, going quiet mid-session, or hanging up mid-call; observations larger than gRPC's 4 MB default; replies over the message limit; a port already in use; requests before start or during a running session; errors on either side reaching the other unchanged; reconnecting after a session closes; a freed host failing cleanly.
- Episode lifecycle (`tests/unit/environment_lifecycle_test.cpp`, `environment_coordinator_test.cpp`, `environment_step_result_test.gd`): agents finishing on different steps; termination taking precedence over truncation; finished agents keeping their final result until reset; failed resets blocking steps; failures leaving no partial output; every auto-reset mode (disabled, same step, next step); seeded and unseeded resets.
- Dynamic populations (`training_host_test.gd`, `environment_lifecycle_test.cpp`, `respawn_example_test.gd`, `Test/rllib/test_godot_dynamic_population.py`): births during observation and result callbacks; departures before and after results are collected; a departed ID never coming back in the same episode; IDs reused after reset with new nodes; an empty starting population; paused agents needing no actions and resuming without losing their ID; RLlib sampling paused and changed-roster episodes.
- Invalid configuration and input (`space_*_test.gd`, `environment_warnings_test.gd`, `components_test.gd`, `tests/unit/spaces_test.cpp`): malformed spaces rejected with the failing field; Inspector warnings for each misconfigured agent; invalid actions rejected without side effects; invalid observations stopping the episode; out-of-range component parameters rejected; integer and float16 bounds checked.
- Inference (`tests/inference/*.cpp`, `schola_inference_test.gd`, `schola_onnx_policy_test.gd`): exported SB3 and RLlib models, including an RLlib LSTM, matching Python's outputs; models that do not fit the agent's spaces or are not models at all; invalid sequence metadata; per-agent recurrent and stacked history, reset between episodes; one agent's failure not stopping the others; agents added or removed while the stepper runs.
- Observation stacking (`tests/unit/stacker_test.cpp`): Box and Dict histories, defaults, inner-axis layouts, and rejecting bad input without consuming history.

## Training with Python

[`check_trainers.py`](../tools/verification/check_trainers.py) runs each example headlessly, connects Schola's Python package over gRPC, and exits with an error if a check fails. Logs, RLlib results, and exported models go to the ignored `Godot/build/verification/`. Build the training extension first, then install both trainers in a Python 3.12 environment. The `dynamic-sampler` check also needs the Python test dependencies listed in the `test` group of `Resources/python/pyproject.toml`.

```powershell
python -m pip install -e "Resources/python[sb3,rllib]"
python Godot/tools/verification/check_trainers.py --godot <path-to-godot-console-exe> all
```

| Check                 | What it does                                                                                                                                                                                                                                        | Result                                                                                                                                                          |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rllib`               | Number-line example, RLlib PPO with separate `runner` and `hopper` policies through `schola rllib train ppo --timesteps 4000 --export-onnx`, then both ONNX policies played back in Godot ([script](../tools/verification/number_line_playback.gd)) | 4,096 steps, 287 episodes, both policies trained; in playback both agents reached the goal on frame 9, the fewest steps possible                                |
| `rllib-stacked`       | Same training with a native 3-observation `ScholaStacker` on `runner` ([script](../tools/verification/stacked_number_line.gd))                                                                                                                      | Runner observation grew from `Box(2)` to `Box(6)` over gRPC; 4,096 steps, 279 episodes, both policies trained                                                   |
| `respawn`             | [Respawn example](../examples/respawn/README.md): one shared `walker` policy while walkers 2 to 6 join mid-episode and others fall, finish, or time out                                                                                             | 4,096 steps, 274 episodes; every walker ID acted (1,288 to 1,518 steps each); mean return 1.27 per walker, the maximum, reached by walking straight to the goal |
| `respawn-limitation`  | Respawn example with its safety rule turned off, so its only walker is replaced in the step it finishes ([script](../tools/verification/respawn_last_walker.gd))                                                                                    | Reproduces the RLlib limitation below                                                                                                                           |
| `dynamic-sampler`     | `Test/rllib/test_godot_dynamic_population.py`: RLlib's sampler against a Godot scene that pauses and resumes agents and changes the roster at reset                                                                                                 | Passed                                                                                                                                                          |
| `race-track`          | RaceTrack with the Schola SB3 wrapper: 600 smoke steps, 1,024 PPO steps, ONNX export, then 120 physics frames of native playback with Python stopped ([script](../tools/verification/race_track_playback.gd))                                       | 3 episode endings, finite observations and rewards; export and playback succeeded with no inference failures                                                    |
| `race-track-parallel` | Same smoke and training across 2 Godot processes with `AsyncVecEnv`, as `train.py --envs 2` does                                                                                                                                                    | 6 episode endings; 2,048 PPO steps and export succeeded                                                                                                         |
| `sequence-export`     | Exports an RLlib old-stack LSTM policy with Schola's exporter                                                                                                                                                                                       | Reproduces the known limitation below                                                                                                                           |

Episode counts are RLlib's `num_episodes_lifetime` and vary between runs because training is stochastic. These runs show that each trainer connects, updates every policy, and handles episode boundaries, and the number-line and respawn policies learned their tasks. They are short runs on small tasks. The RaceTrack evaluation below is the learning benchmark. To train a scene by hand, follow the [number-line example](../examples/multi_agent/README.md), the [respawn example](../examples/respawn/README.md), and the [RaceTrack checks](../examples/race_track/README.md#checks).

## Real Python trainers on macOS arm64

CI builds the macOS arm64 package and loads it in a clean project, but it does not train on it. These runs were checked locally on December 6, 2026,. They used an Apple M3 Pro on macOS 15.5, Godot 4.7.2, Python 3.12, PyTorch 2.14.0, Stable-Baselines3 2.9.0, and Ray 2.54.1. Both extensions were built with `tools/build.sh` (`platform=macos arch=arm64`) against the committed gRPC package. Every native library reports a minimum of macOS 14.0.

| Workflow                                                         | Result                                                                                                                                                                                             |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Number-line example, RLlib PPO, 2 heterogeneous agents           | 4,096 environment steps over 16 iterations, 313 completed environment episodes, mean episode length 9.3 steps; both policies trained and exported `runner.onnx` and `hopper.onnx`; successful exit |
| RaceTrack, `train.py` (Schola SB3 wrapper, production connector) | 2,048 PPO steps on the CPU, then the 5-layout test drive (score 28.2, 34.4 m) and the Dynamo ONNX export; successful exit                                                                          |
| Newly exported RaceTrack policy in native inference              | 600 frames of `race_track_inference.tscn` with no errors, after the Python training process exited                                                                                                 |

The RLlib run used the default `--url localhost`. macOS resolves `localhost` to `::1` first, while the connector listens on `127.0.0.1`, so the run also shows that the client falls back to IPv4. Episode counts come from `env_runners.num_episodes_lifetime`, as in the Windows run.

```sh
godot --headless --path Godot res://examples/multi_agent/main.tscn -- -ScholaPort=8200
schola rllib train ppo --timesteps 4000 --export-onnx --save-final-policy editor --port 8200
python Godot/examples/race_track/train.py --godot godot --headless --steps 2048 --port 8100
```

The native suites were run on the same Mac and revision. Catch2 core passed 138 cases and 1,762 assertions, and Catch2 transport passed 23 cases and 241 assertions. GdUnit4 integration ran 382 cases: 373 executed, 9 skipped for the reasons given above, with no failures, errors or orphans. Catch2 inference passed all 43 cases and 780 assertions, but the process then aborts during shutdown (`recursive_mutex lock failed`, exit 134). The abort also occurs without the macOS deployment-target pin and is not caused by any test. CI does not see it because it runs these suites on Windows.

Ray cannot start its workers when the Python executable's path contains a space, for example a checkout under `My Projects/`. This is a Ray limitation, not a platform one, so the RLlib run used a virtual environment at a path without spaces. The RaceTrack run replaced the committed policy, which was restored with `git restore` afterwards.

## Learning and playback

The committed RaceTrack policy and an untrained baseline were run through the example's evaluator without Python:

| Policy                   | Demo map                    | Average speed | Obstacles avoided after drop | Random layouts completed |
| ------------------------ | --------------------------- | ------------- | ---------------------------- | ------------------------ |
| Untrained                | 61 m, 0 laps, 0 contacts    | 2 km/h        | 0/30                         | 0/10                     |
| Committed trained policy | 1,811 m, 2 laps, 0 contacts | 58 km/h       | 30/30                        | 10/10                    |

The trained policy passed every evaluator threshold and drifted for 67.9 seconds. The untrained car never reached an obstacle, so its lack of contacts does not mean it drove well. The evaluator uses a fixed physics step, so results repeat on the same build and platform; exact floating-point values can differ elsewhere.

```powershell
godot --headless --path Godot --fixed-fps 60 -s res://examples/race_track/demo_check.gd -- res://examples/race_track/policies/race_track_untrained.onnx res://examples/race_track/policies/race_track.onnx
```

## Not covered by this run

- Linux x86_64 packages were built and loaded in CI but not trained or played back locally. macOS arm64 training was checked separately; see [Real Python trainers on macOS arm64](#real-python-trainers-on-macos-arm64).
- Exported Windows debug and release games, running a policy without Python or the training add-on, were checked by hand earlier, not in this run.
- CI checks that each release package loads, but installing a release ZIP and training with its bundled Python wheel was not rerun.
- All local checks used `template_debug` extensions. CI also builds the `template_release` packages.
- Camera capture and camera-driven inference are tested, but no camera policy has been trained to a learning benchmark.
- The monitor and dock are tested through their scene trees, not by screenshots.

## Known limitations

### RLlib ends an episode early on some same-step respawns

RLlib's `MultiAgentEpisode` (Ray 2.54.1, the newest version Schola allows) ends its episode when every agent it already knows has finished, before it registers agents that appear for the first time in that step. If every live agent finishes in the step a replacement is born, RLlib starts a new episode while Godot's continues, sends no action for the newborn on the next step, and Godot stops the session with `missing action for unfinished agent <id>`. Godot reports these steps correctly: driving the same scene over raw gRPC completes every episode. The fix belongs in Schola's shared RLlib adapter or in RLlib, so Unreal Schola's dynamic populations are affected too. Until then, keep at least one agent that RLlib already knows alive in any step where an agent is born. The [respawn example](../examples/respawn/README.md#rllib-and-same-step-respawns) enforces this for every setting: it skips a birth when no walker that was already playing survives the step, and the episode ends instead. The `respawn-limitation` check fails once this is fixed, as a reminder to update this note.

### Camera capture needs a display

Headless runs support training without cameras. Camera sensors read the last completed rendered frame, so an observation can come from before the latest action or from the previous episode. Synchronizing capture with steps is a possible future feature.

### RLlib old-stack sequence policies cannot be exported to ONNX

This is a limitation of Schola's shared Python exporter, not the Godot plugin. `Resources/python/schola/rllib/export.py` passes a Python list as `seq_lens` for old-stack policies, and RLlib fails reading `seq_lens.shape[0]` with `AttributeError: 'list' object has no attribute 'shape'`. Current PyTorch reports this inside a `TorchExportError`. The attention cases in `Test/rllib/test_export_to_onnx.py` remain disabled. The Godot side reads sequence-dimension models: its test fixture is exported with Schola's exporter and a small `ScholaModel` subclass rather than by a trainer, and a separate exported RLlib LSTM policy matches Python in the inference tests. The `sequence-export` check fails once the export succeeds.

### SB3 needs a fixed population

Use RLlib for scenes where agents join, leave, or pause.
