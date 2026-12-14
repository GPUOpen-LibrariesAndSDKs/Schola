// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "inference/onnx_policy.h"
#include "test_helpers.h"

#include <catch_amalgamated.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using schola::OnnxPolicy;
using schola::Status;
using schola::StatusCode;
using schola::testing::load_fixture;

TEST_CASE("load_model reads the model's input and output names", "[inference]") {
	OnnxPolicy policy;
	REQUIRE(load_fixture(policy, "box_scale.onnx").is_ok());
	REQUIRE(policy.get_input_names() == std::vector<std::string>{ "obs" });
	REQUIRE(policy.get_output_names() == std::vector<std::string>{ "action" });
	REQUIRE_FALSE(policy.is_recurrent());
	REQUIRE_FALSE(policy.is_ready());

	REQUIRE(load_fixture(policy, "dict_obs.onnx").is_ok());
	REQUIRE(policy.get_input_names() == std::vector<std::string>{ "a", "b" });
}

TEST_CASE("load_model detects recurrent state", "[inference]") {
	OnnxPolicy policy;
	REQUIRE(load_fixture(policy, "counter.onnx").is_ok());
	REQUIRE(policy.is_recurrent());

	REQUIRE(load_fixture(policy, "counter_seq.onnx").is_ok());
	REQUIRE(policy.is_recurrent());
}

TEST_CASE("unload_model and a failed load leave no model loaded", "[inference]") {
	OnnxPolicy policy;
	REQUIRE_FALSE(policy.is_loaded());
	REQUIRE(load_fixture(policy, "box_scale.onnx").is_ok());
	REQUIRE(policy.is_loaded());

	policy.unload_model();
	REQUIRE_FALSE(policy.is_loaded());
	REQUIRE(policy.get_input_names().empty());

	REQUIRE(load_fixture(policy, "box_scale.onnx").is_ok());
	const std::vector<uint8_t> garbage = { 1, 2, 3, 4, 5 };
	REQUIRE_FALSE(policy.load_model(garbage.data(), garbage.size(), "garbage.onnx").is_ok());
	REQUIRE_FALSE(policy.is_loaded());
}

TEST_CASE("load_model rejects data that is not a model", "[inference]") {
	OnnxPolicy policy;
	const std::vector<uint8_t> garbage = { 1, 2, 3, 4, 5 };
	Status status = policy.load_model(garbage.data(), garbage.size(), "garbage.onnx");
	REQUIRE(status.get_code() == StatusCode::INVALID_DATA);
	REQUIRE_THAT(status.get_message(), ContainsSubstring("garbage.onnx"));

	REQUIRE(policy.load_model(nullptr, 0, "empty.onnx").get_code() == StatusCode::INVALID_ARGUMENT);
}

TEST_CASE("load_model rejects invalid recurrent state", "[inference]") {
	OnnxPolicy policy;

	Status unpaired = load_fixture(policy, "bad_unpaired_state.onnx");
	REQUIRE(unpaired.get_code() == StatusCode::INCOMPATIBLE);
	REQUIRE_THAT(unpaired.get_message(), ContainsSubstring("1 state_in tensors but 0 state_out tensors"));

	Status not_float = load_fixture(policy, "bad_state_int.onnx");
	REQUIRE(not_float.get_code() == StatusCode::INCOMPATIBLE);
	REQUIRE_THAT(not_float.get_message(), ContainsSubstring("must be float"));
	REQUIRE(policy.get_input_names().empty());
}

TEST_CASE("loading another model replaces the previous one", "[inference]") {
	OnnxPolicy policy;
	REQUIRE(load_fixture(policy, "counter.onnx").is_ok());
	REQUIRE(load_fixture(policy, "box_scale.onnx").is_ok());
	REQUIRE_FALSE(policy.is_recurrent());
}

TEST_CASE("invalid sequence metadata fails to load with a clear error", "[inference]") {
	OnnxPolicy policy;
	const std::vector<std::pair<std::string, std::string>> cases = {
		{ "bad_seq_len_text.onnx", "metadata 'state_in_h.max_seq_len' must be an integer, got '2.5'" },
		{ "bad_seq_len_zero.onnx", "metadata 'state_in_h.max_seq_len' must be between 1 and 65536, got 0" },
		{ "bad_seq_len_huge.onnx", "metadata 'state_in_h.max_seq_len' must be between 1 and 65536, got 70000" },
		{ "bad_seq_dim.onnx", "state input 'state_in_h' has its sequence at dimension 2" },
		{ "bad_has_seq_dim.onnx", "metadata 'state_in_h.has_seq_dim' must be True or False, got 'maybe'" },
		{ "bad_seq_undeclared.onnx", "state input 'state_in_h' has a dynamic dimension at index 1, but its metadata declares no sequence" },
		{ "bad_seq_len_fixed.onnx", "state input 'state_in_h' has a sequence of 3 entries, but its metadata declares 4" },
	};
	for (const auto &[file, message] : cases) {
		INFO(file);
		Status status = load_fixture(policy, file);
		REQUIRE_FALSE(status.is_ok());
		REQUIRE_THAT(status.get_message(), ContainsSubstring(message));
		REQUIRE_FALSE(policy.is_loaded());
	}
}

TEST_CASE("has_seq_dim accepts lowercase and numeric booleans", "[inference]") {
	OnnxPolicy policy;
	REQUIRE(load_fixture(policy, "counter_seq_lowercase.onnx").is_ok());
	REQUIRE(policy.get_state_sequence_lengths() == std::vector<int64_t>{ 3 });
}

TEST_CASE("a model without a declared length warns and uses one", "[inference]") {
	OnnxPolicy policy;
	REQUIRE(load_fixture(policy, "counter_seq.onnx").is_ok());
	REQUIRE(policy.get_state_sequence_lengths() == std::vector<int64_t>{ 1 });
	REQUIRE(policy.get_sequence_warnings().size() == 1);
	REQUIRE_THAT(policy.get_sequence_warnings()[0], ContainsSubstring("declares no sequence length"));
}
