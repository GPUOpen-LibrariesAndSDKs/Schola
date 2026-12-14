# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends SceneTree

# Plays RLlib-exported runner and hopper policies in the number-line example
# without Python, one ScholaInferenceStepper per policy, and reports the frame on
# which each agent first reaches the goal.
# Usage: godot --headless --path Godot -s res://tools/verification/number_line_playback.gd -- <runner.onnx> <hopper.onnx>

const FRAMES := 30
const GOAL := 9


func _initialize() -> void:
	call_deferred("_run")


func _run() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2:
		printerr("number_line_playback: expected runner and hopper ONNX paths after --")
		quit(2)
		return
	var scene = load("res://examples/multi_agent/main.tscn").instantiate()
	# Inference only: no training connector waiting for Python.
	scene.get_node("ScholaTrainingConnector").free()
	var failures: Array[String] = []
	var agents := {
		"runner": scene.get_node("Environment/Runner"),
		"hopper": scene.get_node("Environment/Hopper"),
	}
	var models := {"runner": args[0], "hopper": args[1]}
	for id in agents:
		var policy := ScholaOnnxPolicy.new()
		policy.model_path = models[id]
		var stepper := ScholaInferenceStepper.new()
		stepper.name = "%sStepper" % id.capitalize()
		stepper.policy = policy
		stepper.inference_failed.connect(func(message: String): failures.append(message))
		scene.add_child(stepper)
	root.add_child(scene)
	current_scene = scene
	await physics_frame
	for id in agents:
		var stepper = scene.get_node("%sStepper" % id.capitalize())
		var error: int = stepper.add_agent(agents[id])
		if error != OK:
			failures.append("add_agent(%s) returned %d" % [id, error])
	var reached := {}
	for frame in range(1, FRAMES + 1):
		await physics_frame
		for id in agents:
			if not reached.has(id) and agents[id].position == GOAL:
				reached[id] = frame
	if not failures.is_empty():
		printerr("PLAYBACK_FAILED: %s" % [failures])
		quit(1)
		return
	if reached.size() != agents.size():
		printerr("PLAYBACK_FAILED: goal reached by %s within %d frames; positions runner=%d hopper=%d" % [
			reached, FRAMES, agents.runner.position, agents.hopper.position])
		quit(1)
		return
	print("PLAYBACK_OK: runner reached %d on frame %d, hopper on frame %d, no inference failures" % [
		GOAL, reached.runner, reached.hopper])
	quit()
