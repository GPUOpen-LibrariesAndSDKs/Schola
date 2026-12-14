# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends SceneTree

# Plays an ONNX policy in the RaceTrack inference scene for 120 physics frames without Python.
# Usage: godot --headless --path Godot -s res://tools/verification/race_track_playback.gd -- <model.onnx>

const FRAMES := 120


func _initialize() -> void:
	call_deferred("_run")


func _run() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 1:
		printerr("race_track_playback: expected one ONNX model path after --")
		quit(2)
		return
	var scene = load("res://examples/race_track/scenes/race_track_inference.tscn").instantiate()
	var stepper = scene.get_node("InferenceStepper")
	var policy := ScholaOnnxPolicy.new()
	policy.model_path = args[0]
	stepper.policy = policy
	var failures: Array[String] = []
	stepper.inference_failed.connect(func(message: String): failures.append(message))
	root.add_child(scene)
	current_scene = scene
	for i in range(FRAMES):
		await physics_frame
	if not failures.is_empty() or not stepper.enabled:
		printerr("PLAYBACK_FAILED: enabled=%s failures=%s" % [stepper.enabled, failures])
		quit(1)
		return
	print("PLAYBACK_OK: %d physics frames, no inference failures" % FRAMES)
	quit()
