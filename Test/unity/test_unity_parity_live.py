# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Opt-in visual/physics training against the real Unity parity integration host."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("SCHOLA_TEST_UNITY_PARITY") != "1",
    reason="Graphics-enabled Unity parity host not requested",
)


def _protocol():
    from schola.core.protocols.protobuf.grpc_protocol import GrpcProtocol

    return GrpcProtocol(
        "127.0.0.1",
        int(os.environ.get("SCHOLA_TEST_UNITY_PORT", "8000")),
        credential_mode="insecure",
    )


def _record_export(path, observations, action_space):
    """Save a real observation and ONNX actions for independent Unity/Sentis comparison."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values = session.run(None, observations)
    result = {"inputs": [], "outputs": []}
    for name, value in observations.items():
        result["inputs"].append(
            {
                "name": name,
                "shape": list(value.shape[1:]),
                "values": value.flatten().tolist(),
            }
        )
    for output, value in zip(session.get_outputs(), values):
        space = action_space[output.name]
        if hasattr(space, "low"):
            value = np.clip(value, space.low, space.high)
        result["outputs"].append(
            {"name": output.name, "values": value.flatten().tolist()}
        )
    path.with_suffix(".json").write_text(json.dumps(result))
    assert {item.name for item in session.get_inputs()} == {
        "position",
        "rays",
        "camera",
    }
    assert {item.name for item in session.get_outputs()} == {
        "movement",
        "rotation",
        "teleport",
    }


@pytest.mark.skipif(
    os.environ.get("SCHOLA_TEST_UNITY_DISCRETE") == "1",
    reason="SB3 requires compatible teleport mode",
)
def test_live_visual_sb3_train_restore_export(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import NatureCNN
    from schola.scripts.unity import train
    from schola.core.simulators.external_simulator import ExternalSimulator
    from schola.sb3.env import VecEnv

    target = Path(os.environ.get("SCHOLA_TEST_PARITY_OUTPUT", str(tmp_path)))
    target.mkdir(parents=True, exist_ok=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train(
            port=int(os.environ.get("SCHOLA_TEST_UNITY_PORT", "8000")),
            timesteps=128,
            checkpoint=target / "sb3",
            export_onnx=True,
        )
        model = PPO.load(target / "sb3.zip", device="cpu")
        assert isinstance(
            model.policy.features_extractor.extractors["camera"], NatureCNN
        )
        env = VecEnv(ExternalSimulator(), _protocol())
        try:
            obs = env.reset()
            assert obs["camera"].shape == (1, 3, 36, 36)
            assert np.ptp(obs["camera"]) > 0.1
            assert np.max(obs["rays"]) > 0
            _record_export(target / "sb3.onnx", obs, env.action_space)
        finally:
            env.close()
    finally:
        torch.set_num_threads(previous)


def test_live_visual_rllib_train_restore_export(tmp_path):
    ray = pytest.importorskip("ray")
    from ray.rllib.algorithms.ppo import PPO, PPOConfig
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    from schola.rllib.env_runner import ScholaEnvRunner
    from schola.scripts.rllib.utils import build_env_config
    from schola.scripts.rllib.settings import RllibEnvironmentSettings
    from schola.scripts.common.settings import GrpcProtocolConfig, CredentialMode
    from schola.rllib.connectors import schola_env_to_module_image_connector
    from schola.rllib.models import ScholaPPOCatalog, IMAGE_ENCODER_VERSION
    from schola.rllib.export import export_onnx_from_policy
    from schola.core.simulators.external_simulator import ExternalSimulator

    env_config = build_env_config(
        RllibEnvironmentSettings(
            protocol_settings=GrpcProtocolConfig(
                url="127.0.0.1",
                port=int(os.environ.get("SCHOLA_TEST_UNITY_PORT", "8000")),
                credential_mode=CredentialMode.INSECURE,
            )
        )
    )

    target = Path(os.environ.get("SCHOLA_TEST_PARITY_OUTPUT", str(tmp_path)))
    target.mkdir(parents=True, exist_ok=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    algo = None
    ray.init(
        num_cpus=1,
        include_dashboard=False,
        local_mode=True,
        log_to_driver=False,
        object_store_memory=128 * 1024 * 1024,
    )
    try:
        config = (
            PPOConfig()
            .environment(env_config=env_config)
            .framework("torch")
            .resources(num_gpus=0)
            .env_runners(
                env_runner_cls=ScholaEnvRunner,
                num_env_runners=0,
                rollout_fragment_length=16,
                env_to_module_connector=schola_env_to_module_image_connector,
            )
            .learners(num_learners=0)
            .multi_agent(
                policies={"bot"}, policy_mapping_fn=lambda *args, **kwargs: "bot"
            )
            .rl_module(
                rl_module_spec=RLModuleSpec(catalog_class=ScholaPPOCatalog),
                model_config={IMAGE_ENCODER_VERSION: 1},
            )
            .training(train_batch_size_per_learner=32, minibatch_size=16, num_epochs=1)
            .debugging(seed=7, log_level="ERROR")
        )
        algo = config.build_algo()
        before = {k: v.clone() for k, v in algo.get_module("bot").state_dict().items()}
        algo.train()
        assert any(
            not torch.equal(before[k], v)
            for k, v in algo.get_module("bot").state_dict().items()
        )
        observation_space = algo.env_runner.env.single_observation_space["SingleAgent"]
        action_space = algo.env_runner.env.single_action_space["SingleAgent"]
        checkpoint = algo.save_to_path(target / "rllib-checkpoint")
        algo.stop()
        algo = PPO.from_checkpoint(checkpoint)
        export_onnx_from_policy(
            algo.get_module("bot"),
            target / "rllib.onnx",
            observation_space,
            action_space,
        )
        obs, _ = algo.env_runner.env.reset()
        observations = {
            k: np.expand_dims(v, 0) for k, v in obs[0]["SingleAgent"].items()
        }
        _record_export(target / "rllib.onnx", observations, action_space)
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()
        torch.set_num_threads(previous)
