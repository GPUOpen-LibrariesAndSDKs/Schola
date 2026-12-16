# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Exercise real PPO learning over Schola's protocol/environment adapter."""

from unittest.mock import MagicMock
import gymnasium as gym
import numpy as np
import pytest
import torch

ray = pytest.importorskip("ray")
pytest.importorskip("ray.rllib")

from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from schola.core.protocols.base_protocol import BaseRLProtocol
from schola.rllib.env import RayEnv
from schola.rllib.connectors import schola_env_to_module_image_connector
from schola.rllib.models import ScholaPPOCatalog, IMAGE_ENCODER_VERSION
from schola.rllib.export import export_onnx_from_policy


class ProtocolVisionEnv(RayEnv):
    def __init__(self, config=None):
        self.count = 0
        obs = gym.spaces.Dict(
            {
                "camera": gym.spaces.Box(0, 1, (3, 36, 36), np.float32),
                "position": gym.spaces.Box(-1, 1, (3,), np.float32),
                "rays": gym.spaces.Box(0, 1, (6,), np.float32),
            }
        )
        act = gym.spaces.Dict(
            {
                "movement": gym.spaces.Box(-1, 1, (2,), np.float32),
                "rotation": gym.spaces.Box(-1, 1, (1,), np.float32),
                "teleport": gym.spaces.MultiDiscrete([3, 3]),
            }
        )
        protocol = MagicMock(spec=BaseRLProtocol)
        protocol.get_definition.return_value = (
            [["bot"]],
            [{"bot": ""}],
            {0: {"bot": obs}},
            {0: {"bot": act}},
        )
        protocol.send_reset_msg.side_effect = self.reset_message
        protocol.send_action_msg.side_effect = self.action_message
        simulator = MagicMock()
        simulator.supported_protocols = (BaseRLProtocol,)
        super().__init__(protocol, simulator)

    def observe(self):
        return {
            "camera": np.full((3, 36, 36), self.count % 2, np.float32),
            "position": np.zeros(3, np.float32),
            "rays": np.zeros(6, np.float32),
        }

    def reset_message(self, **kwargs):
        self.count = 0
        return {0: {"bot": self.observe()}}, {0: {"bot": {}}}

    def action_message(self, actions, spaces):
        self.count += 1
        return (
            {0: {"bot": self.observe()}},
            {0: {"bot": float(np.mean(actions[0]["bot"]["movement"]))}},
            {0: {"bot": False}},
            {0: {"bot": self.count >= 8}},
            {0: {"bot": {}}},
            None,
            None,
        )


@pytest.mark.timeout(180)
def test_rllib_visual_ppo_trains_restores_and_exports(tmp_path):
    pytest.importorskip("onnxruntime")
    previous_threads = torch.get_num_threads()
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
            .environment(ProtocolVisionEnv)
            .framework("torch")
            .resources(num_gpus=0)
            .env_runners(
                num_env_runners=0,
                rollout_fragment_length=16,
                env_to_module_connector=schola_env_to_module_image_connector,
            )
            .learners(num_learners=0)
            .multi_agent(
                policies={"bot"},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "bot",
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
            not torch.equal(before[k], value)
            for k, value in algo.get_module("bot").state_dict().items()
        )
        checkpoint = algo.save_to_path(tmp_path / "algorithm")
        obs_space = algo.env_runner.env.single_observation_space["bot"]
        act_space = algo.env_runner.env.single_action_space["bot"]
        trained = {k: v.clone() for k, v in algo.get_module("bot").state_dict().items()}
        algo.stop()
        algo = PPO.from_checkpoint(checkpoint)
        for key, value in algo.get_module("bot").state_dict().items():
            torch.testing.assert_close(value, trained[key])
        export_onnx_from_policy(
            algo.get_module("bot"), tmp_path / "vision.onnx", obs_space, act_space
        )
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(tmp_path / "vision.onnx"), providers=["CPUExecutionProvider"]
        )
        outputs = session.run(
            None,
            {k: np.expand_dims(v.sample(), 0) for k, v in obs_space.spaces.items()},
        )
        assert all(np.isfinite(value).all() for value in outputs)
        assert {item.name for item in session.get_inputs()} == {
            "camera",
            "position",
            "rays",
        }
        algo.train()
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()
        torch.set_num_threads(previous_threads)
