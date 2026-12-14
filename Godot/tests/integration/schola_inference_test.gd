# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

class_name ScholaInferenceTest
extends GdUnitTestSuite

const Fixtures := preload("res://tests/integration/support/inference_fixtures.gd")
const TestAgent := preload("res://tests/integration/support/inference_test_agent.gd")


func _agent(observation_size: int, action_size: int, value: Variant) -> ScholaAgent:
	var agent: ScholaAgent = auto_free(TestAgent.new())
	agent.setup(observation_size, action_size, value)
	add_child(agent)
	return agent


func _values(value: Variant) -> Array:
	return Array(value)


func _stepper(file: String) -> ScholaInferenceStepper:
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.policy = Fixtures.policy(file)
	stepper.enabled = false
	add_child(stepper)
	return stepper


func _messages(stepper: ScholaInferenceStepper) -> Array[String]:
	var messages: Array[String] = []
	stepper.inference_failed.connect(func(message: String) -> void: messages.append(message))
	return messages


func _listeners(policy: ScholaOnnxPolicy) -> Array:
	return policy.changed.get_connections().map(func(connection: Dictionary) -> Object: return connection["callable"].get_object())


func test_stepper_is_registered() -> void:
	assert_bool(ClassDB.class_exists("ScholaInferenceStepper")).is_true()


func test_infer_runs_the_model_on_a_gdscript_value() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)
	assert_bool(policy.is_initialized()).is_true()

	var action: Variant = policy.infer(PackedFloat32Array([1.0, 2.0, 3.0]))
	assert_array(_values(action)).contains_exactly([2.0, 4.0, 6.0])


func test_initialize_loads_the_model_by_itself() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)
	assert_bool(policy.is_loaded()).is_true()

	var missing := Fixtures.policy("does_not_exist.onnx")
	assert_int(missing.initialize(_agent(3, 3, null))).is_equal(ERR_FILE_NOT_FOUND)
	assert_str(missing.get_last_error()).starts_with("ScholaOnnxPolicy.load: ")


func test_initialize_rejects_an_agent_whose_spaces_do_not_fit() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(2, 3, null))).is_equal(ERR_INVALID_DATA)
	assert_str(policy.get_last_error()).contains("obs")
	assert_bool(policy.is_initialized()).is_false()


func test_infer_keeps_memory_in_the_state() -> void:
	var policy := Fixtures.policy("counter.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(1, 2, null))).is_equal(OK)
	var state := policy.create_state()
	var observation := PackedFloat32Array([0.0])

	for expected in [0.0, 1.0, 2.0]:
		assert_array(_values(policy.infer(observation, state))).contains_exactly([expected, expected])
	state.reset()
	assert_array(_values(policy.infer(observation, state))).contains_exactly([0.0, 0.0])


func test_infer_needs_a_state_for_a_model_with_memory() -> void:
	var policy := Fixtures.policy("counter.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(1, 2, null))).is_equal(OK)

	assert_that(policy.infer(PackedFloat32Array([0.0]))).is_null()
	assert_str(policy.get_last_error()).contains("create_state()")


func test_infer_rejects_a_state_that_did_not_come_from_create_state() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)

	# A stateless model, so the error must not claim it has memory
	assert_that(policy.infer(PackedFloat32Array([1.0, 2.0, 3.0]), ScholaPolicyState.new())).is_null()
	assert_str(policy.get_last_error()).contains("must come from create_state()")
	assert_str(policy.get_last_error()).not_contains("memory")


func test_last_error_is_cleared_by_the_next_call() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)

	assert_that(policy.infer(PackedFloat32Array([1.0]))).is_null()
	assert_str(policy.get_last_error()).starts_with("ScholaOnnxPolicy.infer: ")
	assert_that(policy.infer(PackedFloat32Array([1.0, 2.0, 3.0]))).is_not_null()
	assert_str(policy.get_last_error()).is_empty()


func test_copy_from_reports_a_state_of_another_size() -> void:
	var short_policy := Fixtures.policy("counter.onnx")
	var long_policy := Fixtures.policy("counter_seq_declared.onnx")
	for policy in [short_policy, long_policy]:
		assert_int(policy.load()).is_equal(OK)
		assert_int(policy.initialize(_agent(1, 2, null))).is_equal(OK)
	var state := short_policy.create_state()

	assert_int(state.copy_from(long_policy.create_state())).is_equal(ERR_INVALID_PARAMETER)
	assert_str(state.get_last_error()).starts_with("ScholaPolicyState.copy_from: ")


func test_initialize_reloads_after_the_model_path_changes() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	var agent := _agent(3, 3, null)
	assert_int(policy.initialize(agent)).is_equal(OK)

	policy.model_path = Fixtures.path("does_not_exist.onnx")
	assert_int(policy.initialize(agent)).is_equal(ERR_FILE_NOT_FOUND)
	assert_bool(policy.is_loaded()).is_false()
	assert_bool(policy.is_initialized()).is_false()

	policy.model_path = Fixtures.path("box_scale.onnx")
	assert_int(policy.initialize(agent)).is_equal(OK)
	assert_array(_values(policy.infer(PackedFloat32Array([1.0, 2.0, 3.0])))).contains_exactly([2.0, 4.0, 6.0])


func test_initialize_takes_the_sequence_length_from_the_model() -> void:
	var policy := Fixtures.policy("counter_seq_declared.onnx")
	assert_bool("max_state_sequence_length" in policy).is_false()
	assert_int(policy.initialize(_agent(1, 2, null))).is_equal(OK)
	assert_str(str(policy.create_state())).contains("3x2")
	assert_array(Array(policy.get_state_sequence_lengths())).contains_exactly([3])


func test_initialize_reports_invalid_sequence_metadata() -> void:
	var policy := Fixtures.policy("bad_seq_len_zero.onnx")
	assert_int(policy.initialize(_agent(1, 2, null))).is_equal(ERR_INVALID_DATA)
	assert_str(policy.get_last_error()).contains("'state_in_h.max_seq_len' must be between 1 and 65536")
	assert_bool(policy.is_initialized()).is_false()


func test_initialize_keeps_a_preloaded_model() -> void:
	var policy := Fixtures.policy("counter.onnx")
	assert_int(policy.load()).is_equal(OK)
	var names := policy.get_input_names()
	assert_int(policy.initialize(_agent(1, 2, null))).is_equal(OK)
	assert_array(policy.get_input_names()).contains_exactly(names)


func test_reloading_keeps_the_policy_and_needs_initialize_again() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.load()).is_equal(OK)
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)

	assert_int(policy.load()).is_equal(OK)
	assert_bool(policy.is_loaded()).is_true()
	assert_bool(policy.is_initialized()).is_false()

	policy.model_path = Fixtures.path("does_not_exist.onnx")
	assert_int(policy.load()).is_equal(ERR_FILE_NOT_FOUND)
	assert_bool(policy.is_loaded()).is_false()


func test_stepper_drives_its_agents_every_step() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)

	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)
	assert_array(_values(agent.actions[0])).contains_exactly([2.0, 4.0, 6.0])


func test_stepper_clamps_a_box_action_to_the_agent_space() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([9.0, 1.0, -9.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)

	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(agent.actions[0])).contains_exactly([10.0, 2.0, -10.0])
	assert_array(_values(stepper.policy.infer(agent.observation))).contains_exactly([10.0, 2.0, -10.0])


func test_stepper_only_skips_the_agent_with_a_discrete_action_outside_its_space() -> void:
	var space := ScholaDiscreteSpace.new()
	space.n = 2
	var bad := _agent(4, 1, PackedFloat32Array([0.0, 0.0, 0.0, 9.0]))
	var good := _agent(4, 1, PackedFloat32Array([9.0, 0.0, 0.0, 0.0]))
	bad.action_space = space
	good.action_space = space
	var stepper := _stepper("discrete.onnx")
	assert_int(stepper.add_agent(bad)).is_equal(OK)
	assert_int(stepper.add_agent(good)).is_equal(OK)

	assert_int(stepper.step()).is_equal(ERR_INVALID_PARAMETER)
	assert_int(bad.actions.size()).is_equal(0)
	assert_array(good.actions).contains_exactly([0])
	assert_int(stepper.policy.infer(bad.observation)).is_equal(3)


func test_stepper_keeps_stepping_after_a_bad_observation() -> void:
	var bad := _agent(3, 3, PackedFloat32Array([1.0, 1.0, 1.0]))
	var good := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)
	assert_int(stepper.add_agent(bad)).is_equal(OK)
	assert_int(stepper.add_agent(good)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)

	bad.observation = PackedFloat32Array([5.0])
	assert_int(stepper.step()).is_equal(ERR_INVALID_PARAMETER)
	assert_int(messages.size()).is_equal(1)
	assert_array(_values(bad.actions[1])).contains_exactly([2.0, 2.0, 2.0])
	assert_array(_values(good.actions[1])).contains_exactly([2.0, 4.0, 6.0])


func test_stepper_adds_the_agents_from_the_inspector_list() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 1.0, 1.0]))
	agent.name = "InspectorAgent"
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.policy = Fixtures.policy("box_scale.onnx")
	stepper.enabled = false
	stepper.agents = [NodePath("../InspectorAgent")]
	add_child(stepper)

	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)


func test_stepper_keeps_a_state_per_agent() -> void:
	var first := _agent(1, 2, PackedFloat32Array([0.0]))
	var second := _agent(1, 2, PackedFloat32Array([0.0]))
	var stepper := _stepper("counter.onnx")
	assert_int(stepper.add_agent(first)).is_equal(OK)
	stepper.step()
	stepper.step()
	assert_int(stepper.add_agent(second)).is_equal(OK)
	stepper.step()

	assert_array(_values(first.actions[2])).contains_exactly([2.0, 2.0])
	assert_array(_values(second.actions[0])).contains_exactly([0.0, 0.0])

	stepper.reset_state(first)
	stepper.step()
	assert_array(_values(first.actions[3])).contains_exactly([0.0, 0.0])
	assert_array(_values(second.actions[1])).contains_exactly([1.0, 1.0])

	assert_int(stepper.remove_agent(first)).is_equal(1)
	stepper.step()
	assert_int(first.actions.size()).is_equal(4)


func test_stepper_fails_after_a_reload_until_its_agents_are_added_again() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)
	assert_int(stepper.add_agent(agent)).is_equal(OK)

	assert_int(stepper.policy.load()).is_equal(OK)
	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(messages.size()).is_equal(1)
	assert_int(agent.actions.size()).is_equal(0)

	assert_int(stepper.remove_agent(agent)).is_equal(1)
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)


func test_stepper_rejects_a_policy_change_during_a_step() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var second := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	var original := stepper.policy
	var messages := _messages(stepper)
	assert_int(stepper.add_agent(first)).is_equal(OK)
	assert_int(stepper.add_agent(second)).is_equal(OK)

	first.on_observe = func() -> void: stepper.policy = Fixtures.policy("box_scale.onnx")
	first.on_act = func() -> void: stepper.policy = Fixtures.policy("box_scale.onnx")
	assert_int(stepper.step()).is_equal(OK)

	assert_object(stepper.policy).is_same(original)
	assert_int(messages.size()).is_equal(2)
	assert_str(messages[0]).contains("set_deferred")
	assert_int(first.actions.size()).is_equal(1)
	assert_int(second.actions.size()).is_equal(1)


func test_stepper_applies_a_deferred_policy_change_after_the_step() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var replacement := Fixtures.policy("box_scale.onnx")
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)

	agent.on_act = func() -> void: stepper.set_deferred("policy", replacement)
	assert_int(stepper.step()).is_equal(OK)
	await get_tree().process_frame

	assert_object(stepper.policy).is_same(replacement)


func test_stepper_interrupts_when_an_observing_agent_leaves_the_tree() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var second := _agent(3, 3, PackedFloat32Array([2.0, 3.0, 4.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(first)).is_equal(OK)
	assert_int(stepper.add_agent(second)).is_equal(OK)
	first.on_observe = func() -> void: remove_child(first)

	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(first.actions.size()).is_equal(0)
	assert_int(second.actions.size()).is_equal(0)
	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(second.actions[0])).contains_exactly([4.0, 6.0, 8.0])


func test_stepper_rejects_immediate_additions_but_accepts_deferred_additions() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var second := _agent(3, 3, PackedFloat32Array([2.0, 3.0, 4.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(first)).is_equal(OK)
	var results: Array = []
	first.on_act = func() -> void:
		results.append(stepper.add_agent(second))
		stepper.call_deferred("add_agent", second)

	assert_int(stepper.step()).is_equal(OK)
	assert_array(results).contains_exactly([ERR_BUSY])
	assert_int(second.actions.size()).is_equal(0)
	first.on_act = Callable()
	await get_tree().process_frame

	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(second.actions[0])).contains_exactly([4.0, 6.0, 8.0])


func test_stepper_reports_a_changed_policy() -> void:
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)
	assert_int(stepper.add_agent(_agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0])))).is_equal(OK)

	stepper.policy = Fixtures.policy("box_scale.onnx")
	assert_int(messages.size()).is_equal(1)
	assert_str(messages[0]).starts_with("ScholaInferenceStepper.policy: ")


func test_stepper_reports_the_same_failure_again_after_a_policy_change() -> void:
	var stepper := _stepper("box_scale.onnx")
	# The observation is the wrong size, so every step fails with the same message
	var agent := _agent(3, 3, PackedFloat32Array([1.0]))
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_not_equal(OK)

	stepper.policy = Fixtures.policy("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	var messages := _messages(stepper)
	assert_int(stepper.step()).is_not_equal(OK)
	assert_int(messages.size()).is_equal(1)
	assert_str(messages[0]).starts_with("ScholaInferenceStepper.step: ")


func test_stepper_rejects_an_agent_outside_the_tree() -> void:
	var agent: ScholaAgent = auto_free(TestAgent.new())
	agent.setup(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)

	assert_int(stepper.add_agent(agent)).is_equal(ERR_INVALID_PARAMETER)
	assert_str(messages[0]).contains("inside the scene tree")
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(0)

	add_child(agent)
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)


func test_stepper_forgets_a_freed_agent() -> void:
	var stepper := _stepper("box_scale.onnx")
	var kept := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var freed := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	assert_int(stepper.add_agent(kept)).is_equal(OK)
	assert_int(stepper.add_agent(freed)).is_equal(OK)

	freed.free()
	assert_int(stepper.step()).is_equal(OK)
	assert_int(kept.actions.size()).is_equal(1)


func test_stepper_steps_by_itself_until_it_is_disabled() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.policy = Fixtures.policy("box_scale.onnx")
	add_child(stepper)
	assert_int(stepper.add_agent(agent)).is_equal(OK)

	for i in 3:
		await get_tree().physics_frame
	var actions: int = agent.actions.size()
	assert_int(actions).is_greater(0)
	assert_array(_values(agent.actions[0])).contains_exactly([2.0, 4.0, 6.0])

	stepper.enabled = false
	for i in 3:
		await get_tree().physics_frame
	assert_int(agent.actions.size()).is_equal(actions)


func test_stepper_survives_an_agent_removed_during_act() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 1.0, 1.0]))
	var second := _agent(3, 3, PackedFloat32Array([2.0, 2.0, 2.0]))
	var third := _agent(3, 3, PackedFloat32Array([3.0, 3.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	for agent in [first, second, third]:
		assert_int(stepper.add_agent(agent)).is_equal(OK)

	second.on_act = func() -> void: stepper.remove_agent(second)
	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(third.actions.size()).is_equal(0)
	assert_int(stepper.step()).is_equal(OK)

	assert_int(first.actions.size()).is_equal(2)
	assert_int(second.actions.size()).is_equal(1)
	assert_array(_values(third.actions[-1])).contains_exactly([6.0, 6.0, 6.0])


func test_stepper_survives_an_agent_freed_during_act() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 1.0, 1.0]))
	var freed := _agent(3, 3, PackedFloat32Array([2.0, 2.0, 2.0]))
	var third := _agent(3, 3, PackedFloat32Array([3.0, 3.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	for agent in [first, freed, third]:
		assert_int(stepper.add_agent(agent)).is_equal(OK)

	first.on_act = func() -> void:
		first.on_act = Callable()
		freed.free()
	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(third.actions.size()).is_equal(0)
	assert_int(stepper.step()).is_equal(OK)

	assert_int(first.actions.size()).is_equal(2)
	assert_array(_values(third.actions[-1])).contains_exactly([6.0, 6.0, 6.0])


func test_stepper_skips_the_frame_when_an_agent_is_removed_during_observe() -> void:
	var first := _agent(3, 3, PackedFloat32Array([1.0, 1.0, 1.0]))
	var second := _agent(3, 3, PackedFloat32Array([2.0, 2.0, 2.0]))
	var third := _agent(3, 3, PackedFloat32Array([3.0, 3.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)
	for agent in [first, second, third]:
		assert_int(stepper.add_agent(agent)).is_equal(OK)

	first.on_observe = func() -> void: stepper.remove_agent(second)
	assert_int(stepper.step()).is_equal(ERR_UNCONFIGURED)
	assert_int(first.actions.size()).is_equal(0)
	assert_str(messages[0]).contains("while observing")

	assert_int(stepper.step()).is_equal(OK)
	assert_int(first.actions.size()).is_equal(1)
	assert_int(second.actions.size()).is_equal(0)
	assert_array(_values(third.actions[0])).contains_exactly([6.0, 6.0, 6.0])


func test_stepper_forgets_an_agent_that_leaves_the_tree() -> void:
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)

	remove_child(agent)
	add_child(agent)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)

	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(2)


func test_stepper_checks_a_new_agent_against_an_initialized_policy() -> void:
	var policy := Fixtures.policy("box_scale.onnx")
	assert_int(policy.initialize(_agent(3, 3, null))).is_equal(OK)
	# Same shapes, but narrower action bounds than the agent the policy was set up with
	var narrow := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	narrow.action_space.low = PackedFloat32Array([-1.0, -1.0, -1.0])
	narrow.action_space.high = PackedFloat32Array([1.0, 1.0, 1.0])
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.policy = policy
	stepper.enabled = false
	add_child(stepper)

	assert_int(stepper.add_agent(narrow)).is_equal(ERR_INVALID_DATA)
	assert_int(policy.initialize(narrow)).is_equal(OK)
	assert_int(stepper.add_agent(narrow)).is_equal(OK)


func test_stepper_forgets_a_reparented_agent() -> void:
	var holder: Node = auto_free(Node.new())
	add_child(holder)
	var agent := _agent(3, 3, PackedFloat32Array([1.0, 2.0, 3.0]))
	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)

	agent.reparent(holder)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)

	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(2)


func test_stepper_reports_errors_through_its_signal() -> void:
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	var messages := _messages(stepper)
	add_child(stepper)

	assert_int(stepper.add_agent(_agent(3, 3, null))).is_equal(ERR_UNCONFIGURED)
	assert_int(messages.size()).is_equal(1)
	assert_str(messages[0]).contains("policy")


func test_stepper_warns_about_missing_configuration() -> void:
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.agents = [NodePath("missing")]
	add_child(stepper)

	var errors := stepper.get_configuration_errors()
	assert_str(errors[0]).contains("policy")
	assert_str(errors[1]).contains("missing")


func test_stepper_follows_edits_to_its_policy() -> void:
	var policy := ScholaOnnxPolicy.new()
	var changes := [0]
	policy.changed.connect(func() -> void: changes[0] += 1)
	policy.model_path = Fixtures.path("box_scale.onnx")
	policy.model_path = Fixtures.path("box_scale.onnx")
	assert_int(changes[0]).is_equal(1)

	# The stepper listens to its current policy only, so its warnings refresh on edits
	var stepper: ScholaInferenceStepper = auto_free(ScholaInferenceStepper.new())
	stepper.policy = policy
	assert_bool(_listeners(policy).has(stepper)).is_true()
	stepper.policy = null
	assert_bool(_listeners(policy).has(stepper)).is_false()


func test_stepper_uses_stacked_space_and_resets_observation_history() -> void:
	var agent := _agent(1, 3, PackedFloat32Array([1.0]))
	var stacker := ScholaStacker.new()
	stacker.stack_size = 3
	stacker.add_new_dimension = false
	agent.observation_adapters = [stacker]

	var stepper := _stepper("box_scale.onnx")
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(agent.actions.back())).contains_exactly([2.0, 0.0, 0.0])

	agent.observation = PackedFloat32Array([2.0])
	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(agent.actions.back())).contains_exactly([4.0, 2.0, 0.0])

	stepper.reset_state(agent)
	assert_int(stepper.step()).is_equal(OK)
	assert_array(_values(agent.actions.back())).contains_exactly([4.0, 0.0, 0.0])


func test_stepper_rejects_an_agent_it_already_has_and_keeps_its_history() -> void:
	var agent := _agent(1, 3, PackedFloat32Array([1.0]))
	var stacker := ScholaStacker.new()
	stacker.stack_size = 3
	stacker.add_new_dimension = false
	agent.observation_adapters = [stacker]
	var stepper := _stepper("box_scale.onnx")
	var messages := _messages(stepper)
	assert_int(stepper.add_agent(agent)).is_equal(OK)
	assert_int(stepper.step()).is_equal(OK)
	agent.observation = PackedFloat32Array([2.0])
	assert_int(stepper.step()).is_equal(OK)

	assert_int(stepper.add_agent(agent)).is_equal(ERR_INVALID_PARAMETER)
	assert_str(messages[0]).contains("already in this stepper")
	agent.actions.clear()
	agent.observation = PackedFloat32Array([3.0])
	assert_int(stepper.step()).is_equal(OK)
	assert_int(agent.actions.size()).is_equal(1)
	assert_array(_values(agent.actions[0])).contains_exactly([6.0, 4.0, 2.0])
