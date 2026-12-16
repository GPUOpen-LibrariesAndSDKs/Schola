# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Versioned PPO image/vector encoder. Unity and ONNX image inputs remain CHW."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.base import ENCODER_OUT, Encoder
from ray.rllib.core.models.configs import ModelConfig
from ray.rllib.core.models.torch.base import TorchModel

IMAGE_ENCODER_VERSION = "schola_image_encoder_version"


def is_image_space(space: gym.Space) -> bool:
    """Recognize the normalized CHW contract emitted by CameraSensor."""
    return (
        isinstance(space, gym.spaces.Box)
        and len(space.shape) == 3
        and space.shape[0] in (1, 3)
        and min(space.shape[1:]) >= 36
        and np.all(space.low == 0)
        and np.all(space.high == 1)
    )


def has_image_space(space: gym.Space) -> bool:
    return is_image_space(space) or (
        isinstance(space, gym.spaces.Dict)
        and any(has_image_space(leaf) for leaf in space.spaces.values())
    )


@dataclass
class ImageVectorEncoderConfig(ModelConfig):
    observation_space: gym.Space | None = None
    latent_dim: int = 256

    @property
    def output_dims(self):
        return (self.latent_dim,)

    def build(self, framework: str):
        if framework != "torch":
            raise ValueError("Schola image models require torch.")
        return ImageVectorEncoder(self)


class ImageVectorEncoder(TorchModel, Encoder):
    """A CNN per image leaf and one shared vector branch, followed by fusion."""

    def __init__(self, config: ImageVectorEncoderConfig):
        TorchModel.__init__(self, config)
        Encoder.__init__(self, config)
        space = config.observation_space
        if not isinstance(space, gym.spaces.Dict):
            raise ValueError("Image/vector models require a Dict observation space.")
        if not all(isinstance(leaf, gym.spaces.Box) for leaf in space.spaces.values()):
            raise ValueError("Image/vector observations must be direct Box leaves.")
        self.image_keys = tuple(
            k for k, leaf in space.spaces.items() if is_image_space(leaf)
        )
        self.vector_keys = tuple(k for k in space.spaces if k not in self.image_keys)
        self.cnn = nn.ModuleList()
        for key in self.image_keys:
            shape = space[key].shape
            conv = nn.Sequential(
                nn.Conv2d(shape[0], 16, 8, stride=4),
                nn.ReLU(),
                nn.Conv2d(16, 32, 4, stride=2),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3),
                nn.ReLU(),
                nn.Flatten(),
            )
            with torch.no_grad():
                features = conv(torch.zeros(1, *shape)).shape[-1]
            self.cnn.append(nn.Sequential(conv, nn.Linear(features, 128), nn.ReLU()))
        vector_size = sum(int(np.prod(space[k].shape)) for k in self.vector_keys)
        self.vector = (
            nn.Sequential(nn.Linear(vector_size, 128), nn.ReLU())
            if vector_size
            else None
        )
        self.fusion = nn.Sequential(
            nn.Linear(
                128 * (len(self.image_keys) + int(self.vector is not None)),
                config.latent_dim,
            ),
            nn.ReLU(),
        )

    def _forward(self, inputs: dict, **kwargs) -> dict:
        obs = inputs[Columns.OBS]
        features = [
            cnn(obs[key].float()) for key, cnn in zip(self.image_keys, self.cnn)
        ]
        if self.vector is not None:
            vectors = torch.cat(
                [obs[key].float().flatten(start_dim=1) for key in self.vector_keys],
                dim=-1,
            )
            features.append(self.vector(vectors))
        return {ENCODER_OUT: self.fusion(torch.cat(features, dim=-1))}


class ScholaPPOCatalog(PPOCatalog):
    """Default PPO catalog for vectors; image dictionaries select our CHW encoder."""

    @classmethod
    def _get_encoder_config(
        cls, observation_space, model_config_dict, action_space=None
    ):
        if isinstance(observation_space, gym.spaces.Dict) and has_image_space(
            observation_space
        ):
            if model_config_dict.get(IMAGE_ENCODER_VERSION) != 1:
                raise ValueError("Image models require schola_image_encoder_version=1.")
            if model_config_dict.get("use_lstm"):
                raise ValueError(
                    "Schola's built-in image encoder currently supports feed-forward PPO. Disable use_lstm."
                )
            return ImageVectorEncoderConfig(observation_space=observation_space)
        return super()._get_encoder_config(
            observation_space=observation_space,
            model_config_dict=model_config_dict,
            action_space=action_space,
        )
