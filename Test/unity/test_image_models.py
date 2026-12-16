# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Image/vector contracts without importing Unreal-only test fixtures."""

import numpy as np
import gymnasium as gym
import pytest
import torch

pytest.importorskip("ray.rllib")

from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule,
)
from ray.rllib.core.rl_module.rl_module import RLModule, RLModuleSpec
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from schola.rllib.models import ScholaPPOCatalog, IMAGE_ENCODER_VERSION
from schola.rllib.connectors import schola_env_to_module_image_connector
from schola.rllib.export import ScholaRLModule


def observation_space():
    return gym.spaces.Dict(
        {
            "camera": gym.spaces.Box(0, 1, (3, 36, 36), np.float32),
            "position": gym.spaces.Box(-1, 1, (3,), np.float32),
            "rays": gym.spaces.Box(0, 1, (6,), np.float32),
        }
    )


def action_space():
    return gym.spaces.Dict(
        {
            "movement": gym.spaces.Box(-1, 1, (2,), np.float32),
            "rotation": gym.spaces.Box(-1, 1, (1,), np.float32),
            "teleport": gym.spaces.MultiDiscrete([3, 3]),
        }
    )


def module():
    return RLModuleSpec(
        module_class=DefaultPPOTorchRLModule,
        observation_space=observation_space(),
        action_space=action_space(),
        catalog_class=ScholaPPOCatalog,
        model_config={IMAGE_ENCODER_VERSION: 1, "vf_share_layers": True},
    ).build()


def tensors(space, batch=2):
    return {
        key: torch.tensor(np.stack([leaf.sample() for _ in range(batch)]))
        for key, leaf in space.spaces.items()
    }


def test_encoder_learns_from_pixels_and_vectors():
    torch.manual_seed(3)
    model = module()
    obs = tensors(observation_space())
    out = model.forward_train({"obs": obs})["action_dist_inputs"]
    out.square().sum().backward()
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad)
        for n, p in model.named_parameters()
        if "cnn" in n
    )
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad)
        for n, p in model.named_parameters()
        if "vector" in n
    )
    changed = dict(obs, camera=1 - obs["camera"])
    assert not torch.allclose(
        out, model.forward_train({"obs": changed})["action_dist_inputs"]
    )


def test_connector_preserves_chw_and_flattens_only_vector_agents():
    vision = observation_space()
    vector = gym.spaces.Dict({"position": gym.spaces.Box(-1, 1, (3,), np.float32)})
    obs = gym.spaces.Dict({"visual": vision, "vector": vector})
    actions = gym.spaces.Dict(
        {"visual": action_space(), "vector": gym.spaces.Discrete(2)}
    )
    connector = schola_env_to_module_image_connector(
        None, {"__env_single__": (obs, actions)}
    )
    episode = MultiAgentEpisode(
        observations=[{"visual": vision.sample(), "vector": vector.sample()}]
    )
    connector(rl_module=None, batch={}, episodes=[episode])
    assert episode.agent_episodes["visual"].get_observations(-1)["camera"].shape == (
        3,
        36,
        36,
    )
    assert episode.agent_episodes["vector"].get_observations(-1).shape == (3,)
    assert isinstance(connector.observation_space["visual"], gym.spaces.Dict)
    assert isinstance(connector.observation_space["vector"], gym.spaces.Box)


def test_checkpoint_restore_and_onnx_keep_named_image_inputs(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model = module()
    obs = tensors(observation_space())
    before = model.forward_inference({"obs": obs})["action_dist_inputs"].detach()
    model.save_to_path(tmp_path / "module")
    restored = RLModule.from_checkpoint(tmp_path / "module")
    torch.testing.assert_close(
        before, restored.forward_inference({"obs": obs})["action_dist_inputs"]
    )
    wrapper = ScholaRLModule(restored, observation_space(), action_space())
    path = tmp_path / "vision.onnx"
    wrapper.save_as_onnx(path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert {item.name for item in session.get_inputs()} == set(obs)
    assert session.get_inputs()[0].shape[0] in (
        "batch_size",
        "batch",
        1,
        2,
    ) or isinstance(session.get_inputs()[0].shape[0], str)
    for batch in (1, 2):
        sample = tensors(observation_space(), batch)
        expected = wrapper(*(sample[key] for key in wrapper.input_obs_keys))
        actual = session.run(
            None, {key: value.numpy() for key, value in sample.items()}
        )
        for want, got in zip(expected, actual):
            np.testing.assert_allclose(want.detach().numpy(), got, rtol=1e-4, atol=1e-5)


def test_vector_catalog_and_old_checkpoint_path_remain_available():
    model = RLModuleSpec(
        module_class=DefaultPPOTorchRLModule,
        observation_space=gym.spaces.Box(-1, 1, (3,), np.float32),
        action_space=gym.spaces.Discrete(2),
        catalog_class=ScholaPPOCatalog,
        model_config={IMAGE_ENCODER_VERSION: 1},
    ).build()
    assert model.forward_inference({"obs": torch.zeros(1, 3)})[
        "action_dist_inputs"
    ].shape == (1, 2)


def test_eval_selects_versioned_images_and_legacy_vector_connector():
    from schola.scripts.rllib.eval.eval import _build_eval_config
    from schola.rllib.connectors import schola_env_to_module_flatten_connector
    from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec

    for version, factory in (
        ({}, schola_env_to_module_flatten_connector),
        ({IMAGE_ENCODER_VERSION: 1}, schola_env_to_module_image_connector),
    ):
        spec = MultiRLModuleSpec(
            rl_module_specs={"bot": RLModuleSpec(model_config=version)}
        )
        config = _build_eval_config(
            {},
            num_env_runners=0,
            spec=spec,
            policies={"bot"},
            policy_mapping_fn=lambda *args: "bot",
            rllib_log_level="ERROR",
        )
        assert config._env_to_module_connector is factory


def test_external_rllib_config_does_not_import_unreal_launcher():
    import subprocess
    import sys

    # A fresh interpreter catches accidental imports even if other tests already loaded modules.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import platform, sys
platform.system = lambda: "Darwin"
from schola.scripts.rllib.utils import build_env_config
from schola.scripts.rllib.settings import RllibEnvironmentSettings
from schola.scripts.common.settings import GrpcProtocolConfig
config = build_env_config(RllibEnvironmentSettings(protocol_settings=GrpcProtocolConfig(port=8000)))
assert config["simulator"].__name__ == "ExternalSimulator"
assert "schola.core.utils.ubt" not in sys.modules
""",
        ],
        check=True,
    )
