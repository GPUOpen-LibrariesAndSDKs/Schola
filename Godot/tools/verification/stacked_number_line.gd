# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends SceneTree

# Runs the number-line example with a 3-observation ScholaStacker on the runner.
# Used by check_trainers.py; pass --ScholaPort=<port> after "--" as for the plain scene.

func _initialize() -> void:
	var scene = load("res://examples/multi_agent/main.tscn").instantiate()
	var stacker := ScholaStacker.new()
	stacker.stack_size = 3
	stacker.add_new_dimension = false
	scene.get_node("Environment/Runner").observation_adapters = [stacker]
	var connector = scene.get_node("ScholaTrainingConnector")
	connector.start_timeout_sec = 120
	connector.step_timeout_sec = 120
	root.add_child.call_deferred(scene)
	set_deferred("current_scene", scene)
