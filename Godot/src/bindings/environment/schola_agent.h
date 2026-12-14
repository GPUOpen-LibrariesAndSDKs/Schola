// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "bindings/adapters/schola_observation_adapter.h"
#include "bindings/spaces/schola_space.h"
#include "core/environment/agent.h"
#include <godot_cpp/variant/typed_array.hpp>

#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/classes/ref.hpp>
#include <godot_cpp/classes/script.hpp>
#include <godot_cpp/core/gdvirtual.gen.inc>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/string.hpp>
#include <godot_cpp/variant/variant.hpp>

#include <memory>
#include <vector>

class ScholaSpace;
class ScholaSensor;
class ScholaActuator;

// Godot-facing config node for one agent
// When it has a ScholaEnvironment ancestor, that environment owns its training lifecycle
// A standalone agent is valid for local inference in a shipped game, where the
// training-only environment is absent
class ScholaAgent : public godot::Node {
	GDCLASS(ScholaAgent, godot::Node)

public:
	ScholaAgent();
	std::vector<ScholaSensor *> get_sensors() const;
	std::vector<ScholaActuator *> get_actuators() const;
	~ScholaAgent() override;

	/** Pause training participation without ending this agent's trajectory. */
	void set_training_paused(bool p_paused);
	bool is_training_paused() const;

	// IDs must be unique within one environment
	// empty agent_id : use the godot node name
	// nonempty id : use configured value
	void set_agent_id(const godot::String &p_agent_id);
	// Returns the configured Inspector value, including an empty fallback setting.
	godot::String get_agent_id() const;
	/**
	 * Returns the explicit ID, or this node's current name when the ID is empty.
	 * Uses neither the scene path nor an object ID, so replicated environments can
	 * retain matching agent IDs. Callers must check uniqueness within each environment.
	 */
	godot::String get_resolved_agent_id() const;

	// Agents with the same nonempty type may share a training policy
	// empty agent_type : use this agent's resolved ID as its type
	// nonempty type : use configured value
	void set_agent_type(const godot::String &p_agent_type);
	// Returns the configured Inspector value, including an empty fallback setting
	godot::String get_agent_type() const;
	/** Returns the explicit type, or the resolved agent ID when the type is empty */
	godot::String get_resolved_agent_type() const;
	// The core adapter copies the resolved type into InteractionDefinition::agent_type.

	// Inspector properties. They hold Ref<T> so several agents can share one resource.
	void set_observation_adapters(const godot::TypedArray<ScholaObservationAdapter> &p_adapters);
	godot::TypedArray<ScholaObservationAdapter> get_observation_adapters() const;

	void set_observation_space(const godot::Ref<ScholaSpace> &p_observation_space);
	godot::Ref<ScholaSpace> get_observation_space() const;
	void set_action_space(const godot::Ref<ScholaSpace> &p_action_space);
	godot::Ref<ScholaSpace> get_action_space() const;
	/** Runtime composition, separate from the serialized Inspector properties. */
	godot::Ref<ScholaSpace> get_effective_observation_space() const;
	godot::Ref<ScholaSpace> get_effective_action_space() const;
	void invalidate_interaction();
	uint64_t get_interaction_revision() const;

	/** Metadata queries include inherited hooks and never execute user code. */
	bool has_code_defined_spaces() const;
	bool has_code_defined_observation_space() const;
	bool has_code_defined_action_space() const;

	/**
	 * Optional space hooks. Each returns a non-null ScholaSpace and overrides
	 * only its corresponding Inspector or component space. Invalid results do
	 * not fall back. The first successful define() snapshots both spaces;
	 * failures save neither side and may be retried. Use deterministic startup
	 * configuration without gameplay side effects. Editor queries never run
	 * these hooks, and Inspector getters keep returning authored resources.
	 */
	GDVIRTUAL0R(godot::Ref<ScholaSpace>, _define_observation_space)
	GDVIRTUAL0R(godot::Ref<ScholaSpace>, _define_action_space)

	/**
	 * Override in GDScript: report what this agent currently sees.
	 *
	 * In:   nothing.
	 *
	 * Does: called every step, after _act(). Read the world and build a
	 *       value matching the agent's declared observation space. The
	 *       world may not yet reflect this step's action.
	 *
	 * Out:  a Variant, converted into a Point using that space.
	 */
	GDVIRTUAL0R(godot::Variant, _observe)

	/**
	 * Override in GDScript: carry out one action.
	 *
	 * In:   a Variant action, converted from a Point. Validated against the
	 *       action space only when debug validation is on.
	 *
	 * Does: called every step, before _observe(). Apply the action to this
	 *       agent.
	 *
	 * Out:  nothing.
	 */
	GDVIRTUAL1(_act, godot::Variant)

	// returns the core adapter while this node is in the scene tree
	// (ScholaAgent is the Godot wrapper, schola::Agent is the engine-independent abstraction)
	// the adapter is the same whether or not a ScholaEnvironment registers this agent for training
	schola::Agent *get_agent();
	const schola::Agent *get_agent() const;

	// Returns every invalid Inspector configuration; empty when the configuration is valid
	// Reports missing observation or action spaces and invalid space definitions
	// Space errors name the observation or action property and include the space validation reason
	// Code-defined sides skip Inspector checks; each corresponding
	// callback is only run (and checked) by define() at startup, never by this method.
	godot::PackedStringArray get_configuration_errors() const;
	// Adds missing behavior hooks to resource errors for Godot's warning icons.
	godot::PackedStringArray _get_configuration_warnings() const override; // godot hook

protected:
	static void _bind_methods();
	void _notification(int p_what);

private:
	void on_script_changed();
	void refresh_structure_watches();
	void disconnect_structure_watches();
	std::vector<godot::ObjectID> structure_watches;
	void disconnect_space_signals();
	void connect_space_signals();
	void refresh_configuration_warnings();

	// Stores the Inspector value; an empty ID means use this node's name
	uint64_t interaction_revision = 0;
	godot::String agent_id;
	bool training_paused = false;
	// Stores the Inspector value; an empty type means use the resolved agent ID
	godot::String agent_type;
	godot::TypedArray<ScholaObservationAdapter> observation_adapters;
	godot::Ref<ScholaSpace> observation_space;
	godot::Ref<ScholaSpace> action_space;
	std::unique_ptr<schola::Agent> agent_adapter;
	std::vector<godot::Ref<godot::Script>> watched_scripts;
};
