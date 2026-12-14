# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends SceneTree

# Runs the respawn example so that its only walker times out on every step and
# is replaced in that same step. The example refuses such births, so this swaps
# in unsafe_respawn_environment.gd, which allows them. RLlib's MultiAgentEpisode
# ends its episode when every agent it already knows finishes, before it
# registers the newborn, so this reproduces the limitation recorded in
# Godot/docs/verification.md.
# Used by check_trainers.py; pass --ScholaPort=<port> after "--".

func _initialize() -> void:
	var scene = load("res://examples/respawn/main.tscn").instantiate()
	var environment = scene.get_node("Environment")
	environment.set_script(load("res://tools/verification/unsafe_respawn_environment.gd"))
	environment.initial_walkers = 1
	environment.spawn_interval = 0
	environment.respawn_on_finish = true
	environment.max_age = 1
	var connector = scene.get_node("ScholaTrainingConnector")
	connector.start_timeout_sec = 120
	connector.step_timeout_sec = 120
	root.add_child.call_deferred(scene)
	set_deferred("current_scene", scene)
