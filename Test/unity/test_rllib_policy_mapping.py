# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Policy mapping for heterogeneous Unity agent definitions."""

import pytest

from schola.core.protocols.protobuf.deserialize import from_proto
from schola.core.utils.id_manager import IdManager
from schola.generated.Definitions_pb2 import TrainingDefinition
from schola.generated.Spaces_pb2 import BoxSpace, Space


def _box_space(size):
    return Space(
        box_space=BoxSpace(
            shape_dimensions=[size],
            dimensions=[BoxSpace.BoxSpaceDimension(low=-1, high=1) for _ in range(size)],
        )
    )


@pytest.fixture
def unity_agent_ids():
    definition = TrainingDefinition()
    agents = definition.environment_definitions.add().agent_definitions
    # Slots without a policy group use the protobuf default.
    agents["agent_0"].obs_space.CopyFrom(_box_space(1))
    agents["agent_0"].action_space.discrete_space.high = 2
    agents["agent_1"].obs_space.CopyFrom(_box_space(2))
    agents["agent_1"].action_space.CopyFrom(_box_space(1))

    ids, agent_types, _, _ = from_proto(definition)
    return IdManager(ids, agent_types)


def test_unity_agent_types_default_to_empty(unity_agent_ids):
    assert unity_agent_ids.agent_types_for_env(0) == {"agent_0": "", "agent_1": ""}


def _policy_mapping(id_manager):
    pytest.importorskip("ray.rllib")
    from schola.rllib.env import RayEnv

    # Populate the state used by BaseRayEnv.make_agent_to_policy without a simulator.
    env = object.__new__(RayEnv)
    env.id_manager = id_manager
    env.possible_agents = id_manager.ids[0]
    return env.make_agent_to_policy()


def test_heterogeneous_unity_agents_use_distinct_rllib_policies(unity_agent_ids):
    assert _policy_mapping(unity_agent_ids) == {
        "agent_0": "agent_0",
        "agent_1": "agent_1",
    }


def test_unity_agents_share_rllib_policies_only_with_configured_groups():
    definition = TrainingDefinition()
    agents = definition.environment_definitions.add().agent_definitions
    for agent_id, agent_type, obs_size in (
        ("tagger_0", "Tagger", 1),
        ("tagger_1", "Tagger", 1),
        ("runner_0", "Runner", 2),
        ("solo_0", "", 1),
    ):
        agent = agents[agent_id]
        agent.agent_type = agent_type
        agent.obs_space.CopyFrom(_box_space(obs_size))
        agent.action_space.discrete_space.high = 2

    ids, agent_types, _, _ = from_proto(definition)
    assert _policy_mapping(IdManager(ids, agent_types)) == {
        "tagger_0": "Tagger",
        "tagger_1": "Tagger",
        "runner_0": "Runner",
        "solo_0": "solo_0",
    }
