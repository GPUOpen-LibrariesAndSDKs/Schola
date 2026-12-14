#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
"""Run the real-trainer checks recorded in Godot/docs/verification.md.

Each check starts a Godot example headlessly, connects Schola's Python package
over gRPC, and fails with a non-zero exit code if the workflow breaks.

    python Godot/tools/verification/check_trainers.py --godot <godot> all

Requires a built training extension and `pip install -e "Resources/python[sb3,rllib]"`.
The `dynamic-sampler` check also needs pytest and pytest-timeout.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PROJECT = REPOSITORY_ROOT / "Godot"
NUMBER_LINE_SCENE = "res://examples/multi_agent/main.tscn"
RESPAWN_SCENE = "res://examples/respawn/main.tscn"
RESPAWN_LAST_WALKER = "res://tools/verification/respawn_last_walker.gd"
STACKED_SCRIPT = "res://tools/verification/stacked_number_line.gd"
NUMBER_LINE_PLAYBACK = "res://tools/verification/number_line_playback.gd"
RACE_TRACK_PLAYBACK = "res://tools/verification/race_track_playback.gd"
CHECKS = [
    "rllib",
    "rllib-stacked",
    "respawn",
    "respawn-limitation",
    "dynamic-sampler",
    "race-track",
    "race-track-parallel",
    "sequence-export",
]


class CheckFailed(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def start_godot(options, arguments, log_name):
    log = (options.output / log_name).open("w", encoding="utf-8")
    process = subprocess.Popen(
        [options.godot, "--headless", "--path", str(PROJECT), *arguments],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return process, log


def stop_godot(process, log):
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    log.close()


def run_godot_script(options, script, arguments, log_name, success):
    log_path = options.output / log_name
    with log_path.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            [
                options.godot,
                "--headless",
                "--path",
                str(PROJECT),
                "-s",
                script,
                "--",
                *arguments,
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
    text = log_path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if success in line]
    require(result.returncode == 0 and lines, f"{script} failed; see {log_path}")
    return lines[-1]


def scene_spaces(options, arguments, port, log_name):
    from schola.core.protocols.protobuf.grpc_protocol import GrpcProtocol

    game, log = start_godot(
        options, [*arguments, "--", f"--ScholaPort={port}"], log_name
    )
    protocol = GrpcProtocol("localhost", port)
    try:
        protocol.start()
        protocol.send_startup_msg()
        _, _, observations, actions = protocol.get_definition()
        return observations[0], actions[0]
    finally:
        try:
            protocol.close()
        finally:
            stop_godot(game, log)


def train_rllib(options, name, arguments, port):
    """Trains PPO for 4,000 steps with the Schola CLI and exports every policy to ONNX."""
    storage = options.output / name
    shutil.rmtree(storage, ignore_errors=True)
    game, log = start_godot(
        options, [*arguments, "--", f"--ScholaPort={port}"], f"{name}-godot.log"
    )
    try:
        with (options.output / f"{name}.log").open("w", encoding="utf-8") as output:
            trainer = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "schola.scripts.launch",
                    "rllib",
                    "train",
                    "ppo",
                    "--timesteps",
                    "4000",
                    "--export-onnx",
                    "--checkpoint-dir",
                    str(storage),
                    "editor",
                    "--port",
                    str(port),
                ],
                cwd=REPOSITORY_ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
    finally:
        stop_godot(game, log)
    require(
        trainer.returncode == 0,
        f"RLlib exited with {trainer.returncode}; see {name}.log",
    )
    results = list(storage.glob("*/*/result.json"))
    require(len(results) == 1, f"expected one RLlib trial under {storage}")
    result = json.loads(results[0].read_text().splitlines()[-1])
    require(
        result["num_env_steps_sampled_lifetime"] >= 4000,
        "fewer than 4,000 environment steps",
    )
    models = {path.stem: path for path in results[0].parent.glob("*.onnx")}
    return result, models


def trained_steps(result, policies):
    learners = result["learners"]
    trained = {
        policy: learners.get(policy, {}).get("num_module_steps_trained_lifetime", 0)
        for policy in policies
    }
    require(all(trained.values()), f"a policy was not trained: {trained}")
    return trained


def summary(result):
    runners = result["env_runners"]
    return (
        f"{int(result['num_env_steps_sampled_lifetime'])} environment steps, "
        f"{int(runners['num_episodes_lifetime'])} episodes, "
        f"mean episode length {runners['episode_len_mean']:.2f}"
    )


def check_number_line(options, mode, port):
    arguments = [NUMBER_LINE_SCENE] if mode == "plain" else ["-s", STACKED_SCRIPT]
    observations, actions = scene_spaces(
        options, arguments, port, f"rllib-{mode}-spaces-godot.log"
    )
    expected = (2,) if mode == "plain" else (6,)
    require(
        observations["runner"].shape == expected,
        f"runner observation shape {observations['runner'].shape}, expected {expected}",
    )
    print(
        f"RLLIB_SPACES {mode}: observations={observations} actions={actions}",
        flush=True,
    )

    result, models = train_rllib(options, f"rllib-{mode}", arguments, port)
    trained = trained_steps(result, ("runner", "hopper"))
    print(
        f"RLLIB_OK {mode}: {summary(result)}, trained module steps {trained}",
        flush=True,
    )
    if mode != "plain":
        return
    require({"runner", "hopper"} <= models.keys(), f"exported models: {sorted(models)}")
    line = run_godot_script(
        options,
        NUMBER_LINE_PLAYBACK,
        [str(models["runner"].resolve()), str(models["hopper"].resolve())],
        "rllib-plain-playback.log",
        "PLAYBACK_OK",
    )
    print(f"RLLIB_EXPORT_PLAYBACK_OK: {line}", flush=True)


def check_respawn(options, port):
    result, models = train_rllib(options, "respawn", [RESPAWN_SCENE], port)
    trained = trained_steps(result, ("walker",))
    sampled = result["env_runners"]["num_agent_steps_sampled_lifetime"]
    # walker_1 starts the episode; the others are born mid-episode in waves.
    born = [f"walker_{index}" for index in range(2, 7)]
    require(
        all(sampled.get(agent, 0) > 0 for agent in born),
        f"walkers born mid-episode did not all act: {sampled}",
    )
    require("walker" in models, f"exported models: {sorted(models)}")
    returns = result["env_runners"]["agent_episode_returns_mean"]
    print(
        f"RESPAWN_OK: {summary(result)}, trained module steps {trained}; "
        f"agent steps {dict(sorted((k, int(v)) for k, v in sampled.items()))}; "
        f"mean returns {dict(sorted((k, round(v, 2)) for k, v in returns.items()))}",
        flush=True,
    )


def check_respawn_limitation(options, port):
    """Reproduces RLlib ending its episode when every known agent finishes as a newborn arrives."""
    name = "respawn-limitation"
    storage = options.output / name
    shutil.rmtree(storage, ignore_errors=True)
    game, log = start_godot(
        options,
        ["-s", RESPAWN_LAST_WALKER, "--", f"--ScholaPort={port}"],
        f"{name}-godot.log",
    )
    try:
        with (options.output / f"{name}.log").open("w", encoding="utf-8") as output:
            trainer = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "schola.scripts.launch",
                    "rllib",
                    "train",
                    "ppo",
                    "--timesteps",
                    "200",
                    "editor",
                    "--port",
                    str(port),
                ],
                cwd=REPOSITORY_ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
    finally:
        stop_godot(game, log)
    text = (options.output / f"{name}.log").read_text(
        encoding="utf-8", errors="replace"
    )
    if trainer.returncode == 0:
        raise CheckFailed(
            "RLlib now trains same-step respawns of the last agent; "
            "update the known limitation"
        )
    require(
        "missing action for unfinished agent walker_2" in text,
        f"RLlib failed for a different reason; see {name}.log",
    )
    print(
        "RESPAWN_LIMITATION_REPRODUCED: RLlib ends its episode when the last known agent "
        "finishes in the step a replacement is born, then sends no action for the newborn",
        flush=True,
    )


def check_dynamic_sampler(options):
    log_path = options.output / "dynamic-sampler.log"
    with log_path.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "Test/rllib/test_godot_dynamic_population.py",
                "-p",
                "no:cacheprovider",
                "-rs",
            ],
            cwd=REPOSITORY_ROOT,
            env=dict(os.environ, SCHOLA_TEST_GODOT=options.godot),
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
    text = log_path.read_text(encoding="utf-8")
    require(
        result.returncode == 0 and "1 passed" in text,
        f"the RLlib dynamic-population sampler test did not pass; see {log_path}",
    )
    print(
        "DYNAMIC_SAMPLER_OK: RLlib sampled paused, resumed and changed-roster episodes",
        flush=True,
    )


def load_race_track_trainer():
    spec = importlib.util.spec_from_file_location(
        "race_track_train", PROJECT / "examples/race_track/train.py"
    )
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    return train


def check_race_track(options, first_port, processes):
    """SB3 smoke, training and export; with one process, also native playback."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from schola.sb3.export import save_model_as_onnx

    train = load_race_track_trainer()
    torch.set_num_threads(2)
    name = "race-track" if processes == 1 else f"race-track-{processes}-processes"
    model_path = options.output / f"{name}.onnx"
    model_path.unlink(missing_ok=True)
    ports = [first_port + index for index in range(processes)]
    games = [
        start_godot(
            options,
            ["--fixed-fps", "60", train.SCENE, "--", f"--ScholaPort={port}"],
            f"{name}-godot-{port}.log",
        )
        for port in ports
    ]
    env = None
    try:
        env = train.connect_all(ports)
        require(
            env.num_envs == processes,
            f"{env.num_envs} environments, expected {processes}",
        )
        env.reset()
        episodes = 0
        for _ in range(600):
            observations, rewards, done, _ = env.step(
                np.array([[0.0, 1.0]] * processes, dtype=np.float32)
            )
            require(
                all(np.isfinite(value).all() for value in observations.values()),
                "non-finite observation",
            )
            require(np.isfinite(rewards).all(), "non-finite reward")
            episodes += int(done.sum())
        require(episodes > 0, "no episode ended in 600 steps")
        print(
            f"RACE_TRACK_SMOKE_OK: {processes} Godot process(es), 600 steps each, "
            f"{episodes} episode endings",
            flush=True,
        )
        model = PPO(
            "MultiInputPolicy",
            env,
            **train.PPO_SETTINGS,
            seed=7,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=1024 * processes)
        save_model_as_onnx(model, str(model_path), env.unmerged_action_space)
        print(
            f"RACE_TRACK_TRAIN_OK: {1024 * processes} PPO steps across {processes} "
            f"process(es), exported {model_path.name}",
            flush=True,
        )
    finally:
        train.stop(None, env)
        for game, log in games:
            stop_godot(game, log)

    if processes == 1:
        line = run_godot_script(
            options,
            RACE_TRACK_PLAYBACK,
            [str(model_path.resolve())],
            "race-track-playback.log",
            "PLAYBACK_OK",
        )
        print(f"RACE_TRACK_PLAYBACK_OK: {line}", flush=True)


def check_sequence_export(options):
    import gymnasium as gym
    import numpy as np
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
    from schola.rllib.export import export_onnx_from_policy

    observation = gym.spaces.Box(-1, 1, (4,), dtype=np.float32)
    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False
        )
        .to_dict()
    )
    config["model"].update(use_lstm=True, lstm_cell_size=16, max_seq_len=10)
    policy = PPOTorchPolicy(observation, gym.spaces.Discrete(2), config)
    try:
        export_onnx_from_policy(
            policy,
            options.output / "old_stack_lstm.onnx",
            observation_space=observation,
        )
    except Exception as error:
        details = traceback.format_exc()
        (options.output / "sequence-export.log").write_text(details, encoding="utf-8")
        require(
            "'list' object has no attribute 'shape'" in details,
            f"export failed for a different reason: {type(error).__name__}",
        )
        print(
            "SEQUENCE_EXPORT_LIMITATION_REPRODUCED: RLlib old-stack LSTM export "
            "fails on list seq_lens",
            flush=True,
        )
        return
    raise CheckFailed("old-stack LSTM export now succeeds; update the known limitation")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--godot",
        default=os.environ.get("GODOT", "godot"),
        help="Godot 4.7.2 executable (default: $GODOT or godot on PATH)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "build/verification",
        help="directory for logs, RLlib results and exported models",
    )
    parser.add_argument("checks", nargs="+", choices=[*CHECKS, "all"])
    options = parser.parse_args()
    options.output = options.output.resolve()
    options.output.mkdir(parents=True, exist_ok=True)
    checks = CHECKS if "all" in options.checks else options.checks

    runners = {
        "rllib": lambda: check_number_line(options, "plain", 18231),
        "rllib-stacked": lambda: check_number_line(options, "stacked", 18232),
        "respawn": lambda: check_respawn(options, 18233),
        "respawn-limitation": lambda: check_respawn_limitation(options, 18238),
        "dynamic-sampler": lambda: check_dynamic_sampler(options),
        "race-track": lambda: check_race_track(options, 18234, 1),
        "race-track-parallel": lambda: check_race_track(options, 18236, 2),
        "sequence-export": lambda: check_sequence_export(options),
    }
    failed = []
    for check in checks:
        try:
            runners[check]()
        except Exception as error:
            failed.append(check)
            print(f"FAILED {check}: {error}", file=sys.stderr, flush=True)
    if failed:
        sys.exit(f"Trainer checks failed: {', '.join(failed)}. Logs: {options.output}")
    print(f"All trainer checks passed. Logs: {options.output}")


if __name__ == "__main__":
    main()
