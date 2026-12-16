# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

"""Reset settings belong to Schola environments, not flattened SB3 agent slots."""

from unittest.mock import AsyncMock, MagicMock

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from schola.core.protocols.async_base_protocol import AsyncBaseRLProtocol
from schola.core.protocols.base_protocol import BaseRLProtocol
from schola.core.protocols.protobuf.grpc_protocol import GrpcProtocol
from schola.core.simulators.base_simulator import BaseSimulator
from schola.sb3.async_env import AsyncVecEnv
from schola.sb3.env import VecEnv


@pytest.fixture
def make_env():
    environments = []

    def create(ids, *, asynchronous=False, segments=None):
        groups = segments if segments is not None else [ids]
        protocols = []
        simulators = []
        for group in groups:
            protocol_type = AsyncBaseRLProtocol if asynchronous else BaseRLProtocol
            protocol = MagicMock(spec=protocol_type)
            protocol.properties = {}
            space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
            definitions = {
                i: {agent: space for agent in agents} for i, agents in enumerate(group)
            }
            definition = (
                group,
                [{agent: "test" for agent in agents} for agents in group],
                definitions,
                definitions,
            )
            observations = [
                {agent: np.zeros(1, dtype=np.float32) for agent in agents}
                for agents in group
            ]
            infos = [{agent: {} for agent in agents} for agents in group]

            def reset(
                *, seeds, options, group=group, observations=observations, infos=infos
            ):
                # Exercise the actual protobuf conversion: every generated ID must
                # identify a real environment, even when each has several agents.
                message = GrpcProtocol("127.0.0.1", 1).prepare_reset_msg(seeds, options)
                assert all(i < len(group) for i in message.reset.environments)
                assert len(seeds) == len(options) == len(group)
                return observations, infos

            step = (
                observations,
                [{agent: 0.0 for agent in agents} for agents in group],
                [{agent: False for agent in agents} for agents in group],
                [{agent: False for agent in agents} for agents in group],
                infos,
                {},
                {},
            )
            mock = AsyncMock if asynchronous else MagicMock
            protocol.start = mock()
            protocol.close = mock()
            protocol.send_startup_msg = mock()
            protocol.get_definition = mock(return_value=definition)
            protocol.send_reset_msg = mock(side_effect=reset)
            protocol.send_action_msg = mock(return_value=step)
            simulator = MagicMock(spec=BaseSimulator)
            simulator.supported_protocols = (BaseRLProtocol,)
            simulator.supported_async_protocols = (AsyncBaseRLProtocol,)
            protocols.append(protocol)
            simulators.append(simulator)
        env = (
            AsyncVecEnv(simulators, protocols)
            if asynchronous
            else VecEnv(simulators[0], protocols[0])
        )
        environments.append(env)
        return env, protocols

    yield create
    for env in environments:
        env.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "ids",
    [
        [["a"]],
        [["a", "b"]],
        [["a"], ["a"]],
        [["a", "b"], ["a", "b"]],
        [["a"], ["a", "b", "c"], ["a", "b"]],
    ],
)
def test_reset_routes_seed_and_options_once_per_environment(
    make_env, ids, asynchronous
):
    env, (protocol,) = make_env(ids, asynchronous=asynchronous)
    slot_seeds = env.seed(17)
    slot_options = [
        {"level": f"environment-{i}"} for i, agents in enumerate(ids) for _ in agents
    ]
    env.set_options(slot_options)
    observations = env.reset()
    first_slots = np.cumsum([0] + [len(agents) for agents in ids[:-1]]).tolist()
    protocol.send_reset_msg.assert_called_once_with(
        seeds=[slot_seeds[i] for i in first_slots],
        options=[slot_options[i] for i in first_slots],
    )
    assert len(slot_seeds) == observations.shape[0] == env.num_envs
    protocol.send_reset_msg.reset_mock()
    env.reset()
    protocol.send_reset_msg.assert_called_once_with(
        seeds=[None] * len(ids), options=[{} for _ in ids]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_broadcast_array_options_and_vecmonitor_preserve_one_shot_settings(
    make_env, asynchronous
):
    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    options = {"start": np.array([1, 2])}
    env.set_options(options)
    options["start"][0] = 9
    monitored = VecMonitor(env)
    monitored.reset()
    sent = protocol.send_reset_msg.call_args.kwargs
    assert sent["seeds"] == [None]
    assert len(sent["options"]) == 1
    np.testing.assert_array_equal(sent["options"][0]["start"], [1, 2])
    protocol.send_reset_msg.reset_mock()
    monitored.reset()
    protocol.send_reset_msg.assert_called_once_with(seeds=[None], options=[{}])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_conflicting_agent_options_fail_before_any_reset_and_can_be_corrected(
    make_env, asynchronous
):
    ids = [["a", "b"], ["a", "b"]]
    env, (protocol,) = make_env(ids, asynchronous=asynchronous)
    env.seed(17)
    env.set_options([{}, {}, {"level": "easy"}, {"level": "hard"}])
    with pytest.raises(ValueError, match="environment 1.*same reset options"):
        env.reset()
    protocol.send_reset_msg.assert_not_called()
    env.set_options({"level": "easy"})
    env.reset()
    protocol.send_reset_msg.assert_called_once_with(
        seeds=[17, 19], options=[{"level": "easy"}, {"level": "easy"}]
    )


def test_async_segments_split_settings_by_environment_count(make_env):
    segments = [[["a", "b"], ["a"]], [["a", "b", "c"]]]
    env, protocols = make_env(None, asynchronous=True, segments=segments)
    env.seed(17)
    env.set_options(
        [{"level": "first"}] * 2 + [{"level": "second"}] + [{"level": "third"}] * 3
    )
    assert env.reset().shape == (6, 1)
    protocols[0].send_reset_msg.assert_called_once_with(
        seeds=[17, 19], options=[{"level": "first"}, {"level": "second"}]
    )
    protocols[1].send_reset_msg.assert_called_once_with(
        seeds=[20], options=[{"level": "third"}]
    )


def test_conflicting_options_in_later_async_segment_do_not_reset_earlier_segment(
    make_env,
):
    env, protocols = make_env(None, asynchronous=True, segments=[[["a"]], [["a", "b"]]])
    env.set_options([{}, {"level": "easy"}, {"level": "hard"}])
    with pytest.raises(ValueError, match="environment 1.*same reset options"):
        env.reset()
    for protocol in protocols:
        protocol.send_reset_msg.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_invalid_options_length_fails_before_reset(make_env, asynchronous):
    env, (protocol,) = make_env([["a", "b"], ["a", "b"]], asynchronous=asynchronous)
    env.set_options({"level": "saved"})
    with pytest.raises(ValueError, match="options.*4|4.*options"):
        env.set_options([{}])
    protocol.send_reset_msg.assert_not_called()
    env.reset()
    protocol.send_reset_msg.assert_called_once_with(
        seeds=[None, None], options=[{"level": "saved"}, {"level": "saved"}]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("options", [None, [None, None], [{}, None]])
def test_none_options_normalize_to_empty_dicts(make_env, asynchronous, options):
    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    env.set_options({"level": "old"})
    env.set_options(options)
    env.reset()
    protocol.send_reset_msg.assert_called_once_with(seeds=[None], options=[{}])


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "options", ["easy", 7, ({}, {}), [{}, 1], [{}, "easy"], [{}, []]]
)
def test_invalid_option_types_do_not_replace_pending_settings(
    make_env, asynchronous, options
):
    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    env.set_options({"level": "saved"})
    with pytest.raises(TypeError, match="options|Options"):
        env.set_options(options)
    protocol.send_reset_msg.assert_not_called()
    env.reset()
    protocol.send_reset_msg.assert_called_once_with(
        seeds=[None], options=[{"level": "saved"}]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        (1, "1"),
        (1, 1.0),
        (True, 1),
        ({"start": [1]}, {"start": ["1"]}),
        (np.array([1], dtype=np.int32), np.array([1], dtype=np.int64)),
    ],
)
def test_shared_options_preserve_python_types(make_env, asynchronous, values):
    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    env.set_options([{"level": values[0]}, {"level": values[1]}])
    with pytest.raises(ValueError, match="same reset options"):
        env.reset()
    protocol.send_reset_msg.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_matching_nested_array_options_are_forwarded_without_conversion(
    make_env, asynchronous
):
    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    options = [
        {"start": {"positions": [np.array([1, 2])]}, "level": 1} for _ in range(2)
    ]
    env.set_options(options)
    env.reset()
    sent = protocol.send_reset_msg.call_args.kwargs["options"][0]
    assert type(sent["level"]) is int
    np.testing.assert_array_equal(sent["start"]["positions"][0], [1, 2])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_custom_protocol_options_do_not_require_string_conversion(
    make_env, asynchronous
):
    class TypedOption:
        def __str__(self):
            raise AssertionError("The adapter must leave serialization to the protocol")

    env, (protocol,) = make_env([["a", "b"]], asynchronous=asynchronous)
    # This protocol preserves Python objects rather than serializing to protobuf.
    protocol.send_reset_msg.side_effect = None
    protocol.send_reset_msg.return_value = (
        [{agent: np.zeros(1, dtype=np.float32) for agent in ("a", "b")}],
        [{agent: {} for agent in ("a", "b")}],
    )
    env.set_options({"payload": TypedOption()})
    env.reset()
    assert isinstance(
        protocol.send_reset_msg.call_args.kwargs["options"][0]["payload"], TypedOption
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ids", [[["a", "b"]], [["a", "b"], ["a", "b"]]])
def test_seeded_ppo_learns_with_multiple_agents(make_env, ids, asynchronous):
    env, _ = make_env(ids, asynchronous=asynchronous)
    model = PPO(
        "MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=1, seed=7, device="cpu"
    )
    model.learn(total_timesteps=8 * env.num_envs)
    assert model.num_timesteps == 8 * env.num_envs
