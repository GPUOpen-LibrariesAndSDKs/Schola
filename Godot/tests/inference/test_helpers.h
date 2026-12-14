// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "core/environment/interaction_definition.h"
#include "core/spaces/space.h"
#include "inference/onnx_policy.h"
#include "test_fixtures_path.h"

#include <catch_amalgamated.hpp>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace schola::testing {

inline std::vector<uint8_t> read_fixture(const std::string &p_name) {
	std::ifstream file(std::string(SCHOLA_TEST_FIXTURES_DIR) + "/" + p_name, std::ios::binary);
	REQUIRE(file.is_open());
	return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

inline Status load_fixture(OnnxPolicy &r_policy, const std::string &p_name) {
	const std::vector<uint8_t> bytes = read_fixture(p_name);
	return r_policy.load_model(bytes.data(), bytes.size(), p_name);
}

inline Space box(int32_t p_size, float p_bound = 10.0f) {
	return Space(BoxSpace{ std::vector<float>(p_size, -p_bound), std::vector<float>(p_size, p_bound), { p_size } });
}

inline InteractionDefinition definition(Space p_observation, Space p_action) {
	InteractionDefinition result;
	result.observation_space = std::move(p_observation);
	result.action_space = std::move(p_action);
	return result;
}

} // namespace schola::testing
