# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Short visual PPO checks using the same observation/action schemas as Unity."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class VisionTask(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Dict(
            {
                "camera": gym.spaces.Box(0, 1, (3, 36, 36), np.float32),
                "position": gym.spaces.Box(-1, 1, (3,), np.float32),
                "rays": gym.spaces.Box(0, 1, (6,), np.float32),
            }
        )
        # The actual Unity adapter merges these same Box leaves for SB3.
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self.count = 0

    def observe(self):
        return {
            "camera": np.full((3, 36, 36), self.count % 2, np.float32),
            "position": np.full(3, min(self.count / 8, 1), np.float32),
            "rays": np.zeros(6, np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        return self.observe(), {}

    def step(self, action):
        self.count += 1
        return self.observe(), float(np.mean(action)), False, self.count >= 8, {}


def test_sb3_visual_ppo_updates_restores_and_exports_all_actuators(tmp_path):
    pytest.importorskip("onnxruntime")
    from schola.sb3.export import SB3PPOModel

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = DummyVecEnv([VisionTask])
    try:
        model = PPO(
            "MultiInputPolicy",
            env,
            n_steps=16,
            batch_size=8,
            n_epochs=1,
            policy_kwargs={"features_extractor_kwargs": {"normalized_image": True}},
            device="cpu",
            seed=3,
        )
        before = {k: v.clone() for k, v in model.policy.state_dict().items()}
        model.learn(32)
        assert any(
            not torch.equal(before[k], v) for k, v in model.policy.state_dict().items()
        )
        model.save(tmp_path / "vision")
        restored = PPO.load(tmp_path / "vision.zip", device="cpu")
        obs = env.reset()
        np.testing.assert_allclose(
            model.predict(obs, deterministic=True)[0],
            restored.predict(obs, deterministic=True)[0],
        )
        actions = gym.spaces.Dict(
            {
                "movement": gym.spaces.Box(-1, 1, (2,), np.float32),
                "rotation": gym.spaces.Box(-1, 1, (1,), np.float32),
                "teleport": gym.spaces.Box(-1, 1, (2,), np.float32),
            }
        )
        wrapper = SB3PPOModel(restored.policy, action_space=actions)
        wrapper.save_as_onnx(tmp_path / "vision.onnx")
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(tmp_path / "vision.onnx"), providers=["CPUExecutionProvider"]
        )
        assert {x.name for x in session.get_inputs()} == set(obs)
        assert {x.name for x in session.get_outputs()} == set(actions.spaces)
        got = session.run(None, obs)
        expected = wrapper(*(torch.tensor(obs[k]) for k in wrapper.input_obs_keys))
        for want, output in zip(expected, got):
            np.testing.assert_allclose(
                want.detach().numpy(), output, rtol=1e-4, atol=1e-5
            )
    finally:
        env.close()
        torch.set_num_threads(previous_threads)


def test_unity_train_command_selects_cnn_and_preserves_all_action_keys(
    monkeypatch, tmp_path
):
    from schola.scripts.unity import train
    import schola.core.protocols.protobuf.grpc_protocol as grpc_protocol
    import schola.sb3.env as sb3_env
    from stable_baselines3.common.torch_layers import NatureCNN

    class DictTask(VisionTask):
        def __init__(self):
            super().__init__()
            self.action_space = gym.spaces.Dict(
                {
                    "movement": gym.spaces.Box(-1, 1, (2,), np.float32),
                    "rotation": gym.spaces.Box(-1, 1, (1,), np.float32),
                    "teleport": gym.spaces.Box(-1, 1, (2,), np.float32),
                }
            )

        def step(self, action):
            # Schola VecEnv splits merged actions internally; this toy task consumes the same flat vector.
            return super().step(action)

    monkeypatch.setattr(grpc_protocol, "GrpcProtocol", lambda *args, **kwargs: None)
    monkeypatch.setattr(sb3_env, "VecEnv", lambda *args: DummyVecEnv([DictTask]))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train(timesteps=128, checkpoint=tmp_path / "unity_visual", export_onnx=True)
        model = PPO.load(tmp_path / "unity_visual.zip", device="cpu")
        assert isinstance(
            model.policy.features_extractor.extractors["camera"], NatureCNN
        )
        assert set(getattr(model, "__unmerged_action_space").spaces) == {
            "movement",
            "rotation",
            "teleport",
        }
        assert (tmp_path / "unity_visual.onnx").exists()
    finally:
        torch.set_num_threads(previous_threads)
