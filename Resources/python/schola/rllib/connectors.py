# Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""
RLlib connector factories for Schola env runners.
"""

from ray.rllib.connectors.env_to_module import FlattenObservations

import gymnasium as gym
import numpy as np
from ray.rllib.connectors.connector_v2 import ConnectorV2
from schola.rllib.models import has_image_space


class ScholaImageObservations(ConnectorV2):
    """Preserve image dictionaries; vector-only agents keep flattened observations."""

    def recompute_output_observation_space(
        self, input_observation_space, input_action_space
    ):
        return gym.spaces.Dict(
            {
                agent: (
                    space
                    if has_image_space(space)
                    else gym.spaces.Box(
                        -np.inf, np.inf, (gym.spaces.utils.flatdim(space),), np.float32
                    )
                )
                for agent, space in input_observation_space.spaces.items()
            }
        )

    def __call__(self, *, rl_module, batch, episodes, **kwargs):
        for episode in self.single_agent_episode_iterator(
            episodes, agents_that_stepped_only=True
        ):
            space = self.input_observation_space[episode.agent_id]
            if not has_image_space(space):
                episode.set_observations(
                    at_indices=-1,
                    new_data=gym.spaces.utils.flatten(
                        space, episode.get_observations(-1)
                    ).astype(np.float32),
                )
            episode.observation_space = self.observation_space[episode.agent_id]
        return batch


def schola_env_to_module_image_connector(env, spaces=None, device=None):
    """PPO's opt-in image path; old checkpoint eval retains the flatten factory."""
    if env is not None:
        obs, actions = env.single_observation_space, env.single_action_space
    elif spaces is not None and "__env_single__" in spaces:
        obs, actions = spaces["__env_single__"]
    else:
        raise ValueError("Image connector requires an env or '__env_single__' spaces.")
    return ScholaImageObservations(
        input_observation_space=obs, input_action_space=actions
    )


def schola_env_to_module_flatten_connector(env, spaces=None, device=None):
    """Return ``FlattenObservations`` for Schola multi-agent env runners.

    RLlib may invoke this with a live ``env`` or with ``spaces`` only before the env
    exists. In the ``spaces`` path, ``spaces`` must contain ``__env_single__`` mapping
    to ``(observation_space, action_space)``.
    """
    if env is not None:
        return FlattenObservations(
            input_observation_space=env.single_observation_space,
            input_action_space=env.single_action_space,
            multi_agent=True,
        )
    if spaces is None or "__env_single__" not in spaces:
        raise ValueError(
            "Schola env_to_module connector requires a constructed env or "
            "`spaces` containing '__env_single__' (observation_space, action_space). "
            f"Got env={env!r}, spaces_keys={None if spaces is None else list(spaces)}."
        )
    obs_space, action_space = spaces["__env_single__"]
    return FlattenObservations(
        input_observation_space=obs_space,
        input_action_space=action_space,
        multi_agent=True,
    )
