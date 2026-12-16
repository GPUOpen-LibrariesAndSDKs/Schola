# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Tests schola unity train connects to Unity's GymService without a Unity Editor."""

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

import schola.core.protocols.protobuf.grpc_protocol as grpc_protocol
import schola.sb3.env as sb3_env
from schola.scripts.unity import app, train


class _ReachTarget(gym.Env):
    def __init__(self):
        box = gym.spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {"agent_position": box, "target_position": box}
        )
        self.action_space = gym.spaces.Dict(
            {"translate": gym.spaces.Box(-0.1, 0.1, shape=(3,), dtype=np.float32)}
        )
        self.agent = np.ones(3, np.float32)

    def _obs(self):
        return {"agent_position": self.agent, "target_position": np.zeros(3, np.float32)}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.agent = np.ones(3, np.float32)
        return self._obs(), {}

    def step(self, action):
        self.agent = (self.agent + np.asarray(action, np.float32)).astype(np.float32)
        return self._obs(), -float(np.linalg.norm(self.agent)), False, False, {}


@pytest.fixture
def captured(monkeypatch):
    captured = {}

    def fake_protocol(url, port, **kwargs):
        captured.update(url=url, port=port, **kwargs)
        return None

    monkeypatch.setattr(grpc_protocol, "GrpcProtocol", fake_protocol)
    monkeypatch.setattr(sb3_env, "VecEnv", lambda *args: DummyVecEnv([_ReachTarget]))
    return captured


def test_train_connects_insecure_grpc_to_unity_port(captured, tmp_path):
    train(port=9123, timeout=12, timesteps=128, checkpoint=tmp_path / "grpc_ppo")

    assert captured == {
        "url": "127.0.0.1",
        "port": 9123,
        "environment_start_timeout": 12,
        "credential_mode": "insecure",
    }
    assert (tmp_path / "grpc_ppo.zip").exists()


def test_train_defaults_to_unreal_gym_service_port(captured, tmp_path):
    train(timesteps=128, checkpoint=tmp_path / "grpc_ppo")

    assert captured["port"] == 8000


def test_tcp_bridge_options_are_gone():
    assert "bridge" not in app
    for removed in ("--unity-port", "--direct"):
        with pytest.raises(SystemExit):
            app(["train", removed, "1"], exit_on_error=True, print_error=False)
