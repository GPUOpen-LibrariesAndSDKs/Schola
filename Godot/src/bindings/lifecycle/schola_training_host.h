// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "core/common/status.h"
#include "core/environment/environment.h"
#include "core/lifecycle/environment_coordinator.h"
#include "core/lifecycle/training_types.h"

#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/core/object_id.hpp>
#include <godot_cpp/variant/dictionary.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

class ScholaEnvironment;

/**
 * @class ScholaTrainingHost
 * @brief Godot-facing owner of one fixed training session.
 *
 * The host discovers ScholaEnvironment descendants in scene-tree order and
 * assigns contiguous environment IDs for the lifetime of the session. It owns
 * the EnvironmentCoordinator but not the Godot environment nodes. All public
 * operations must run on Godot's main thread. A missing environment or a
 * coordinator failure closes the entire session rather than remapping IDs or
 * publishing partial output.
 *
 * Bound methods return a Dictionary with `status` and `value` entries. The
 * status contains integer `code` and String `message` fields; `value` is
 * null on failure.
 */
class ScholaTrainingHost : public godot::Node {
	GDCLASS(ScholaTrainingHost, godot::Node)

public:
	/** Values accepted by set_autoreset_mode(). */
	enum AutoResetMode {
		AUTORESET_SAME_STEP = static_cast<int>(schola::AutoResetMode::SAME_STEP),
		AUTORESET_NEXT_STEP = static_cast<int>(schola::AutoResetMode::NEXT_STEP),
		AUTORESET_DISABLED = static_cast<int>(schola::AutoResetMode::DISABLED),
	};

	/**
	 * @brief Discovers and validates the session's fixed environment set.
	 * @return A Godot result dictionary containing status and a null value.
	 */
	godot::Dictionary initialize_session();
	/**
	 * @brief Sets the AutoResetMode before define() initializes the environments.
	 * @param[in] p_mode One of the AUTORESET_* constants exposed on ScholaTrainingHost.
	 * @return A Godot result dictionary containing status and a null value.
	 */
	godot::Dictionary set_autoreset_mode(int64_t p_mode);
	/**
	 * @brief Initializes the environments and returns their ordered definitions.
	 * @return A Godot result dictionary containing status and the training definition on success.
	 */
	godot::Dictionary define();
	/**
	 * @brief Resets every environment using optional settings keyed by environment ID.
	 * @param[in] p_request Reset settings keyed by environment ID.
	 * @return A Godot result dictionary containing status and initial states on success.
	 */
	godot::Dictionary reset(const godot::Dictionary &p_request);
	/**
	 * @brief Steps every environment using one agent-action dictionary per environment.
	 * @param[in] p_request Ordered environment action dictionaries.
	 * @return A Godot result dictionary containing status and the step result on success.
	 */
	godot::Dictionary step(const godot::Dictionary &p_request);
	/**
	 * @brief Idempotently closes the coordinator and training session.
	 * @return A Godot result dictionary containing status and a null value.
	 */
	godot::Dictionary close();
	/** @brief Whether this session still accepts operations. Call on the main thread. */
	bool is_session_active() const;
	/** @brief Closes the session when the host leaves the scene tree. */
	void _exit_tree() override;

protected:
	static void _bind_methods();

private:
	enum class SessionState {
		CONFIGURING,
		ACTIVE,
		SHUTTING_DOWN,
		CLOSED,
	};

	schola::Status initialize_session_core();
	schola::Status require_active_session() const;
	static schola::Status require_main_thread();
	schola::Status validate_environment_nodes() const;
	schola::Status fail_session(const schola::Status &p_failure);
	schola::Status handle_coordinator_result(const schola::Status &p_status);
	schola::Status run_coordinator(const std::function<schola::Status()> &p_call);
	schola::Status shutdown_core();

	std::vector<godot::ObjectID> environment_ids;
	std::vector<std::unique_ptr<schola::Environment>> checked_environments;
	schola::EnvironmentCoordinator coordinator;
	std::optional<schola::TrainingDefinition> training_definition;
	SessionState session_state = SessionState::CONFIGURING;
	// Set while the coordinator runs gameplay callbacks, which may call back into the host.
	bool in_coordinator = false;
	bool close_requested = false;
};
