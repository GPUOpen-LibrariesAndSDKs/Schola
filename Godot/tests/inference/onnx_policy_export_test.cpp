// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "core/environment/interaction_definition.h"
#include "core/policy/policy_state.h"
#include "core/spaces/space.h"
#include "inference/onnx_policy.h"
#include "test_fixtures_path.h"
#include "test_helpers.h"

#include <catch_amalgamated.hpp>

#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace schola;
using schola::testing::box;
using schola::testing::definition;
using schola::testing::read_fixture;

namespace {

struct Expected {
	std::vector<float> observation;
	std::vector<float> action;
};

std::vector<Expected> read_expected_steps(const std::string &p_name) {
	std::ifstream file(std::string(SCHOLA_TEST_FIXTURES_DIR) + "/" + p_name + ".expected.txt");
	REQUIRE(file.is_open());
	std::vector<Expected> steps;
	std::string line;
	while (std::getline(file, line)) {
		std::istringstream words(line);
		std::string label;
		words >> label;
		if (label == "observation") {
			steps.emplace_back();
		}
		std::vector<float> &values = label == "observation" ? steps.back().observation : steps.back().action;
		for (float value; words >> value;) {
			values.push_back(value);
		}
	}
	return steps;
}

Expected read_expected(const std::string &p_name) {
	const std::vector<Expected> steps = read_expected_steps(p_name);
	REQUIRE(steps.size() == 1);
	return steps.front();
}

void load_and_init(OnnxPolicy &r_policy, const std::string &p_name, Space p_observation, Space p_action) {
	const std::vector<uint8_t> bytes = read_fixture(p_name + ".onnx");
	REQUIRE(r_policy.load_model(bytes.data(), bytes.size(), p_name).is_ok());

	Status status = r_policy.init(definition(std::move(p_observation), std::move(p_action)));
	INFO(status.get_message());
	REQUIRE(status.is_ok());
}

Point think(OnnxPolicy &r_policy, const Point &p_observation, const Space &p_action_space) {
	std::unique_ptr<PolicyState> state;
	REQUIRE(r_policy.create_initial_state(state).is_ok());
	Point action = p_action_space.make_point();
	Status status = r_policy.think(p_observation, *state, action);
	INFO(status.get_message());
	REQUIRE(status.is_ok());
	return action;
}

void require_close(const std::vector<float> &p_values, const std::vector<float> &p_expected, double p_margin) {
	REQUIRE(p_values.size() == p_expected.size());
	for (size_t i = 0; i < p_values.size(); ++i) {
		REQUIRE(p_values[i] == Catch::Approx(p_expected[i]).margin(p_margin));
	}
}

} // namespace

TEST_CASE("an exported PPO policy with a Discrete action matches Python", "[inference]") {
	const Expected expected = read_expected("schola_ppo_discrete");
	OnnxPolicy policy;
	const Space action_space(DiscreteSpace{ 3 });
	load_and_init(policy, "schola_ppo_discrete", box(4, 1.0f), action_space);

	Point action = think(policy, Point(BoxPoint{ expected.observation }), action_space);
	REQUIRE(action.get_if<DiscretePoint>()->value == static_cast<int32_t>(expected.action[0]));
}

TEST_CASE("an exported PPO policy with a Box action matches Python", "[inference]") {
	const Expected expected = read_expected("schola_ppo_box");
	OnnxPolicy policy;
	const Space action_space = box(2, 1.0f);
	load_and_init(policy, "schola_ppo_box", box(3, 1.0f), action_space);

	Point action = think(policy, Point(BoxPoint{ expected.observation }), action_space);
	require_close(action.get_if<BoxPoint>()->values, expected.action, 1e-6);
}

TEST_CASE("an exported RLlib LSTM policy matches Python across steps", "[inference]") {
	const std::vector<Expected> steps = read_expected_steps("schola_rllib_lstm");
	REQUIRE(steps.size() == 6);
	OnnxPolicy policy;
	const Space action_space = box(2, 1.0f);
	load_and_init(policy, "schola_rllib_lstm", box(4, 1.0f), action_space);
	REQUIRE(policy.is_recurrent());

	std::unique_ptr<PolicyState> state;
	REQUIRE(policy.create_initial_state(state).is_ok());
	Point action = action_space.make_point();
	const auto require_action = [&](const Expected &p_step) {
		Status status = policy.think(Point(BoxPoint{ p_step.observation }), *state, action);
		INFO(status.get_message());
		REQUIRE(status.is_ok());
		require_close(action.get_if<BoxPoint>()->values, p_step.action, 1e-5);
	};

	for (const Expected &step : steps) {
		require_action(step);
	}
	state->reset();
	require_action(steps[0]);
}

TEST_CASE("an exported policy with a state sequence uses the length from its metadata", "[inference]") {
	const std::vector<Expected> steps = read_expected_steps("schola_memory_seq");
	REQUIRE(steps.size() == 6);
	OnnxPolicy policy;
	const Space action_space = box(2, 1.0f);
	load_and_init(policy, "schola_memory_seq", box(4, 1.0f), action_space);

	std::unique_ptr<PolicyState> state;
	REQUIRE(policy.create_initial_state(state).is_ok());
	REQUIRE(state->to_string() == "OnnxPolicyState(state_in_memory: 4x3)");
	Point action = action_space.make_point();
	for (const Expected &step : steps) {
		Status status = policy.think(Point(BoxPoint{ step.observation }), *state, action);
		INFO(status.get_message());
		REQUIRE(status.is_ok());
		require_close(action.get_if<BoxPoint>()->values, step.action, 1e-5);
	}
}

TEST_CASE("an exported PPO policy with a Dict observation matches Python", "[inference]") {
	const Expected expected = read_expected("schola_ppo_dict");
	OnnxPolicy policy;
	const Space action_space(MultiDiscreteSpace{ { 3, 2 } });
	load_and_init(policy, "schola_ppo_dict", Space(DictSpace{ { { "position", box(2, 1.0f) }, { "target", box(2, 1.0f) } } }), action_space);

	DictPoint observation{ {
			{ "position", Point(BoxPoint{ { expected.observation[0], expected.observation[1] } }) },
			{ "target", Point(BoxPoint{ { expected.observation[2], expected.observation[3] } }) },
	} };
	Point action = think(policy, Point(observation), action_space);
	REQUIRE(action.get_if<MultiDiscretePoint>()->values == std::vector<int32_t>{ static_cast<int32_t>(expected.action[0]), static_cast<int32_t>(expected.action[1]) });
}

TEST_CASE("an exported PPO policy for the RaceTrack car's component spaces matches Python", "[inference]") {
	const Expected expected = read_expected("schola_ppo_race_car");
	OnnxPolicy policy;
	const Space action_space(DictSpace{ { { "00000000:Controls", box(2, 1.0f) } } });
	load_and_init(policy, "schola_ppo_race_car", Space(DictSpace{ { { "00000000:Track", box(6, 1.0f) }, { "00000001:Velocity", box(3, 1.0f) }, { "00000002:Rays", box(75, 1.0f) }, { "00000003:RoadAhead", box(3, 1.0f) } } }), action_space);

	const auto track_end = expected.observation.begin() + 6;
	const auto velocity_end = track_end + 3;
	const auto rays_end = velocity_end + 75;
	DictPoint observation{ {
			{ "00000000:Track", Point(BoxPoint{ { expected.observation.begin(), track_end } }) },
			{ "00000001:Velocity", Point(BoxPoint{ { track_end, velocity_end } }) },
			{ "00000002:Rays", Point(BoxPoint{ { velocity_end, rays_end } }) },
			{ "00000003:RoadAhead", Point(BoxPoint{ { rays_end, expected.observation.end() } }) },
	} };
	Point action = think(policy, Point(observation), action_space);
	const Point *controls = action.get_if<DictPoint>()->find("00000000:Controls");
	REQUIRE(controls != nullptr);
	require_close(controls->get_if<BoxPoint>()->values, expected.action, 1e-6);
}

TEST_CASE("an exported PPO policy for the camera example's component spaces matches Python", "[inference]") {
	const Expected expected = read_expected("schola_ppo_camera");
	OnnxPolicy policy;
	const size_t pixels = 3 * 64 * 64;
	const Space camera(BoxSpace{ std::vector<float>(pixels, 0.0f), std::vector<float>(pixels, 1.0f), { 3, 64, 64 } });
	const Space action_space(DictSpace{ { { "00000000:Rotation", Space(BoxSpace{ { -10.0f }, { 10.0f }, { 1 } }) } } });
	load_and_init(policy, "schola_ppo_camera", Space(DictSpace{ { { "00000000:Camera", camera } } }), action_space);

	Point action = think(policy, Point(DictPoint{ { { "00000000:Camera", Point(BoxPoint{ expected.observation }) } } }), action_space);
	const Point *rotation = action.get_if<DictPoint>()->find("00000000:Rotation");
	REQUIRE(rotation != nullptr);
	require_close(rotation->get_if<BoxPoint>()->values, expected.action, 1e-6);
}
