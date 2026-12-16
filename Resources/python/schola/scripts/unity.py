# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Commands for connecting and training a running Unity environment."""

from pathlib import Path

from cyclopts import App

app = App(name="unity", help="Connect and train Unity environments through Schola.")

_SHARED_POLICY_RULES = (
    "schola unity train gives every agent its own slot of one shared PPO policy, "
    "so every agent needs the same observation and action spaces and all agents "
    "must finish an episode on the same step. For agents that differ or finish at "
    "different times, train with RLlib against Unity's GymService port."
)


@app.command
def train(
    port: int = 8000,
    timesteps: int = 10000,
    checkpoint: Path = Path("ckpt/unity_ppo"),
    seed: int = 0,
    timeout: float = 30,
    export_onnx: bool = False,
    onnx_path: Path | None = None,
):
    """Train PPO using Schola's existing SB3 environment and save a checkpoint.

    Start Unity Play Mode with a GrpcTrainingServer first. This command connects
    to Unity's GymService on 127.0.0.1:--port with credential_mode=insecure, the
    same way trainers connect to Unreal. --timeout bounds how long to wait for
    Unity to answer StartGymConnector.

    Continuous action spaces must have finite bounds (set
    TranslateActuator.MaxDisplacement above zero).

    A multi-agent Unity environment trains one shared policy: each agent is one
    slot of the vectorized environment, so every agent needs the same observation
    and action spaces and all agents must finish an episode on the same step.
    One rollout collects 128 steps per agent, and timesteps counts agent steps.

    With --export-onnx (or --onnx-path), the final policy is also exported with
    Schola's ONNX exporter so Unity's SentisPolicy can run it.
    """
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor

    from schola.core.error_manager import EnvironmentException
    from schola.core.protocols.protobuf.grpc_protocol import GrpcProtocol
    from schola.core.simulators.external_simulator import ExternalSimulator
    from schola.sb3.env import VecEnv
    from schola.sb3.utils import VecMergeDictActionWrapper

    def _run(protocol: GrpcProtocol):
        try:
            env = VecEnv(ExternalSimulator(), protocol)
        except AssertionError as error:
            # Only space-mismatch asserts map to the shared-policy guidance.
            if "Space Mismatch" not in str(error):
                raise
            raise ValueError(f"{_SHARED_POLICY_RULES}\n{error}") from error
        merge_wrapper = None
        try:
            if isinstance(env.action_space, gym.spaces.Dict):
                try:
                    merge_wrapper = VecMergeDictActionWrapper(env)
                except (TypeError, NotImplementedError) as error:
                    raise ValueError(
                        "SB3 requires compatible action types. When combining movement/rotation with teleport, "
                        "set Teleport Actuator Input Mode to SB3 Continuous, or use RLlib for native mixed actions."
                    ) from error
                env = merge_wrapper
            if isinstance(env.action_space, gym.spaces.Box) and (
                not np.isfinite(env.action_space.low).all()
                or not np.isfinite(env.action_space.high).all()
            ):
                raise ValueError(
                    "Set finite action bounds, e.g. TranslateActuator.MaxDisplacement = 0.1"
                )
            env = VecMonitor(env)
            policy = (
                "MultiInputPolicy"
                if isinstance(env.observation_space, gym.spaces.Dict)
                else "MlpPolicy"
            )
            policy_kwargs = (
                {"features_extractor_kwargs": {"normalized_image": True}}
                if isinstance(env.observation_space, gym.spaces.Dict)
                else {}
            )
            model = PPO(
                policy,
                env,
                n_steps=128,
                batch_size=64,
                seed=seed,
                verbose=1,
                policy_kwargs=policy_kwargs,
            )
            try:
                model.learn(total_timesteps=timesteps)
            except EnvironmentException as error:
                # Raised when agents of one environment finish on different steps.
                raise RuntimeError(f"{_SHARED_POLICY_RULES}\n{error}") from error

            if merge_wrapper is not None:
                action_space = merge_wrapper.unmerged_action_space
                setattr(model, "__unmerged_action_space", action_space)
            else:
                action_space = model.action_space

            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            model.save(checkpoint)
            print(f"Saved Unity policy to {checkpoint}", flush=True)

            if export_onnx or onnx_path is not None:
                from schola.sb3.export import save_model_as_onnx

                target = (
                    onnx_path
                    if onnx_path is not None
                    else checkpoint.with_suffix(".onnx")
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                save_model_as_onnx(model, str(target), action_space=action_space)
                print(f"Exported ONNX policy to {target}", flush=True)
        finally:
            env.close()

    _run(
        GrpcProtocol(
            "127.0.0.1",
            port,
            environment_start_timeout=timeout,
            credential_mode="insecure",
        )
    )


if __name__ == "__main__":
    app()
