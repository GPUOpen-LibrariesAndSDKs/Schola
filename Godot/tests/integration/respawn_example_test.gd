# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

# The respawn example (examples/respawn): walkers join mid-episode with new
# declared IDs, in waves or in the same step another walker finishes, and leave
# when they fall, reach the goal or time out. ScholaTrainingTestClient plays
# Python and drives the real HostTrainingBackend and ScholaTrainingHost, as in
# multi_agent_training_test.gd.
#
# Needs the training extension built with integration_tests=yes (which needs
# gRPC). Without it, the suite is skipped.
extends GdUnitTestSuite

const RespawnEnvironment := preload("res://examples/respawn/respawn_environment.gd")

const BACK := 0
const STAY := 1
const FORWARD := 2
const ALL_IDS := ["walker_1", "walker_2", "walker_3", "walker_4", "walker_5", "walker_6"]

var _previous_scene: Node
var _client: RefCounted
var _environment: ScholaEnvironment


func before(
	_do_skip := not ClassDB.class_exists("ScholaTrainingTestClient"),
	_skip_reason := "Build the training extension with integration_tests=yes (needs gRPC) to run this suite."
) -> void:
	pass


func before_test() -> void:
	_previous_scene = get_tree().current_scene
	_client = ClassDB.instantiate("ScholaTrainingTestClient")
	var root := auto_free(Node.new()) as Node
	root.name = "RespawnTestRoot"
	get_tree().root.add_child(root)
	get_tree().current_scene = root
	_environment = RespawnEnvironment.new() as ScholaEnvironment
	_environment.name = "Environment"
	root.add_child(_environment)
	var host := ScholaTrainingHost.new()
	host.name = "Host"
	root.add_child(host)
	_client.use_host(host)


func after_test() -> void:
	get_tree().current_scene = _previous_scene
	_client = null


# Two walkers that are replaced as soon as they finish, with no waves.
func _use_respawn_on_finish() -> void:
	_environment.initial_walkers = 2
	_environment.spawn_interval = 0
	_environment.respawn_on_finish = true


# Returns the reset observations: {agent_id: observation}.
func _start_episode() -> Dictionary:
	_assert_ok(_client.start(ScholaTrainingHost.AUTORESET_DISABLED))
	_assert_ok(_client.define())
	var reset: Dictionary = _client.reset({})
	_assert_ok(reset)
	return reset.value[0]


# Steps, then lets the frame end so queue_free() removes departed walkers, as it
# does between requests in real training.
func _step(actions: Dictionary) -> Dictionary:
	var step: Dictionary = _client.step([actions])
	_assert_ok(step)
	await get_tree().process_frame
	return step.value.state[0]


func _assert_ok(result: Dictionary) -> void:
	assert_bool(result.ok).override_failure_message(result.message).is_true()


func test_definition_declares_every_possible_walker_with_one_type() -> void:
	_assert_ok(_client.start(ScholaTrainingHost.AUTORESET_DISABLED))
	var definition: Dictionary = _client.define()
	_assert_ok(definition)
	var agents: Dictionary = definition.value[0]
	assert_array(agents.keys()).contains_exactly_in_any_order(ALL_IDS)
	for id in ALL_IDS:
		assert_str(agents[id].agent_type).is_equal("walker")


func test_reset_starts_one_walker_in_the_middle() -> void:
	var agents := _start_episode()
	assert_array(agents.keys()).contains_exactly(["walker_1"])
	assert_int(agents.walker_1).is_equal(3)


func test_waves_add_a_walker_every_two_steps_until_capacity() -> void:
	_start_episode()
	var first := await _step({"walker_1": STAY})
	assert_array(first.keys()).contains_exactly(["walker_1"])
	var second := await _step({"walker_1": STAY})
	# The newborn reports its first observation with zero reward and no action yet.
	assert_array(second.keys()).contains_exactly_in_any_order(["walker_1", "walker_2"])
	assert_int(second.walker_2.observation).is_equal(3)
	assert_float(second.walker_2.reward).is_equal(0.0)

	var live := ["walker_1", "walker_2"]
	for i in range(8):
		var actions := {}
		for id in live:
			actions[id] = STAY
		live = (await _step(actions)).keys()
	assert_array(live).contains_exactly_in_any_order(ALL_IDS)
	assert_int(_environment.births).is_equal(6)


func test_a_fall_is_replaced_by_a_new_id_in_the_same_step() -> void:
	_use_respawn_on_finish()
	_start_episode()
	await _step({"walker_1": BACK, "walker_2": STAY})
	await _step({"walker_1": BACK, "walker_2": STAY})
	var results := await _step({"walker_1": BACK, "walker_2": STAY})

	assert_bool(results.walker_1.terminated).is_true()
	assert_float(results.walker_1.reward).is_equal_approx(-0.1 - 0.01 - 1.0, 0.0001)
	assert_bool(results.has("walker_3")).is_true()
	assert_int(results.walker_3.observation).is_equal(3)
	assert_float(results.walker_3.reward).is_equal(0.0)
	assert_bool(results.walker_3.terminated).is_false()
	assert_bool(_environment.has_node("Walker1")).is_false()

	# Only live walkers act next. The retired ID keeps reporting its unchanged
	# final result until reset, without a node or an action.
	var following := await _step({"walker_2": STAY, "walker_3": FORWARD})
	assert_array(following.keys()).contains_exactly_in_any_order(["walker_1", "walker_2", "walker_3"])
	assert_bool(following.walker_1.terminated).is_true()
	assert_float(following.walker_1.reward).is_equal_approx(-0.1 - 0.01 - 1.0, 0.0001)
	assert_int(following.walker_3.observation).is_equal(4)


func test_reaching_the_goal_terminates_with_the_goal_reward() -> void:
	_use_respawn_on_finish()
	_start_episode()
	await _step({"walker_1": FORWARD, "walker_2": STAY})
	await _step({"walker_1": FORWARD, "walker_2": STAY})
	var results := await _step({"walker_1": FORWARD, "walker_2": STAY})
	assert_bool(results.walker_1.terminated).is_true()
	assert_float(results.walker_1.reward).is_equal_approx(0.1 - 0.01 + 1.0, 0.0001)
	assert_bool(results.has("walker_3")).is_true()


func test_running_out_of_time_truncates_and_respawns() -> void:
	# A wave every step gives the walkers different ages, so one times out
	# while another keeps going and the replacement is allowed.
	_environment.spawn_interval = 1
	_environment.respawn_on_finish = true
	_environment.max_age = 2
	_start_episode()
	await _step({"walker_1": STAY})
	var results := await _step({"walker_1": STAY, "walker_2": STAY})
	assert_bool(results.walker_1.truncated).is_true()
	assert_bool(results.walker_1.terminated).is_false()
	assert_bool(results.walker_2.truncated).is_false()
	assert_array(results.keys()).contains(["walker_3", "walker_4"])


# RLlib stops training if a walker is born in a step where every walker it
# already knows finishes, so the example skips that birth and the episode ends.
func test_no_walker_is_born_when_every_walker_finishes_at_once() -> void:
	_use_respawn_on_finish()
	_start_episode()
	await _step({"walker_1": BACK, "walker_2": BACK})
	await _step({"walker_1": BACK, "walker_2": BACK})
	var results := await _step({"walker_1": BACK, "walker_2": BACK})
	assert_array(results.keys()).contains_exactly_in_any_order(["walker_1", "walker_2"])
	assert_bool(results.walker_1.terminated).is_true()
	assert_bool(results.walker_2.terminated).is_true()
	assert_int(_environment.births).is_equal(2)
	assert_int(_environment.get_agents().size()).is_equal(0)


func test_a_wave_is_skipped_when_the_last_walker_finishes_as_it_arrives() -> void:
	_environment.spawn_interval = 3
	_start_episode()
	await _step({"walker_1": FORWARD})
	await _step({"walker_1": FORWARD})
	var results := await _step({"walker_1": FORWARD})
	assert_bool(results.walker_1.terminated).is_true()
	assert_bool(results.has("walker_2")).is_false()
	assert_int(_environment.births).is_equal(1)


func test_settings_stay_in_range() -> void:
	_environment.capacity = 0
	_environment.initial_walkers = -1
	_environment.spawn_interval = -2
	_environment.max_age = 0
	assert_int(_environment.capacity).is_equal(1)
	assert_int(_environment.initial_walkers).is_equal(1)
	assert_int(_environment.spawn_interval).is_equal(0)
	assert_int(_environment.max_age).is_equal(1)


func test_a_capacity_change_applies_to_the_next_session() -> void:
	_environment.capacity = 8
	_assert_ok(_client.start(ScholaTrainingHost.AUTORESET_DISABLED))
	var definition: Dictionary = _client.define()
	_assert_ok(definition)
	assert_int((definition.value[0] as Dictionary).size()).is_equal(8)
	# Leaving the tree frees the templates, so the test leaves none behind.
	_environment.get_parent().remove_child(_environment)
	_environment.free()


func test_respawns_stop_at_capacity_and_reset_reuses_the_ids() -> void:
	# Two walkers stay put while a wave adds one more each step.
	_environment.initial_walkers = 2
	_environment.spawn_interval = 1
	var live: Array = _start_episode().keys()
	var seen := {}
	for i in range(6):
		var actions := {}
		for id in live:
			actions[id] = STAY
		var results := await _step(actions)
		live = []
		for id in results:
			seen[id] = true
			if not results[id].truncated and not results[id].terminated:
				live.append(id)
	assert_array(seen.keys()).contains_exactly_in_any_order(ALL_IDS)
	assert_int(_environment.births).is_equal(6)

	var reset: Dictionary = _client.reset({})
	_assert_ok(reset)
	assert_array(reset.value[0].keys()).contains_exactly_in_any_order(["walker_1", "walker_2"])
