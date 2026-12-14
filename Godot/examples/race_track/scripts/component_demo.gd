# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends Node3D

const STATUS_OK := 0
const SMOKE_STEPS := 360
const SMOKE_STEER_AFTER := 95
const SMOKE_BRAKE_FROM := 105
const SMOKE_BRAKE_UNTIL := 111
const SMOKE_DRIFT_AFTER := 120
const OBSERVATION_SIZES: Array[int] = [6, 3, 75, 3]

@onready var host: ScholaTrainingHost = $TrainingHost
@onready var agent: RaceTrackAgent = $RaceTrackEnvironment/Car/Agent
@onready var car: ArcadeVehicle = $RaceTrackEnvironment/Car
var telemetry: Label
var running := false
var smoke := false
var steps := 0
var saw_velocity := false
var peak_speed := 0.0
var minimum_upright := 1.0
var maximum_turn := 0.0
var starting_forward := Vector3.ZERO
var saw_drift := false
var saw_drift_dust := false
var saw_sustained_drift := false
var action_key: String


func _ready() -> void:
	smoke = "--race-track-smoke" in OS.get_cmdline_user_args()
	var canvas := CanvasLayer.new()
	add_child(canvas)
	var panel := PanelContainer.new()
	panel.position = Vector2(20, 20)
	canvas.add_child(panel)
	telemetry = Label.new()
	panel.add_child(telemetry)
	await get_tree().physics_frame
	if not _accept(host.initialize_session()) or not _accept(host.set_autoreset_mode(ScholaTrainingHost.AUTORESET_DISABLED)) or not _accept(host.define()):
		return
	action_key = agent.get_effective_action_space().spaces.keys()[0]
	running = _accept(host.reset({}))
	starting_forward = car.global_basis.z


func _accept(result: Dictionary) -> bool:
	if result.status.code == STATUS_OK:
		return true
	running = false
	telemetry.text = "Schola error: " + str(result.status.message)
	push_error(telemetry.text)
	if smoke:
		get_tree().quit(1)
	return false


func _physics_process(_delta: float) -> void:
	if not running:
		return
	if Input.is_physical_key_pressed(KEY_R):
		running = _accept(host.reset({}))
		return
	var steering := float(Input.is_physical_key_pressed(KEY_D)) - float(Input.is_physical_key_pressed(KEY_A))
	var pedal := float(Input.is_physical_key_pressed(KEY_W)) - float(Input.is_physical_key_pressed(KEY_S))
	if smoke:
		pedal = -1.0 if steps >= SMOKE_BRAKE_FROM and steps < SMOKE_BRAKE_UNTIL else 1.0
		steering = 0.6 if steps > SMOKE_STEER_AFTER else 0.0
	var result := host.step({"actions": [{agent.get_resolved_agent_id(): {action_key: PackedFloat32Array([steering, pedal])}}]})
	if not _accept(result):
		return
	var state: Dictionary = result.value.state[0][agent.get_resolved_agent_id()]
	var observation: Dictionary = state.observation
	var keys: Array = agent.get_effective_observation_space().spaces.keys()
	var velocity: PackedFloat32Array = observation[keys[1]]
	saw_velocity = saw_velocity or Vector3(velocity[0], velocity[1], velocity[2]).length() > 0.1
	peak_speed = maxf(peak_speed, car.linear_velocity.length())
	minimum_upright = minf(minimum_upright, car.global_basis.y.dot(Vector3.UP))
	maximum_turn = maxf(maximum_turn, starting_forward.angle_to(car.global_basis.z))
	saw_drift = saw_drift or car.drift_amount > 0.05
	if smoke and steps > SMOKE_DRIFT_AFTER and pedal > 0.0 and car.brake < 1.0 and car.drift_amount > 0.5:
		saw_sustained_drift = true
	for child in car.get_children():
		if child is CPUParticles3D and child.emitting:
			saw_drift_dust = true
	steps += 1
	telemetry.text = "\n".join([
		"RACE TRACK / COMPOSED SENSORS + ACTUATOR",
		"W: throttle  S: brake/drift  A/D: steer  R: reset",
		"Keyboard controller (no trained policy) → native host → components",
		"Steps: %d   Speed: %.1f m/s  Drift: %.0f%%" % [steps, car.linear_velocity.length(), car.drift_amount * 100.0],
		"Track [offset / 5m, direction]: %s" % [observation[keys[0]]],
		"Velocity [forward, right, up] / 2m/s: %s" % [velocity],
		"Controls [steering, pedal]: %s" % [Vector2(steering, pedal)],
		"Reward: %.3f" % state.reward,
	])
	if smoke and (state.terminated or state.truncated):
		_fail("Keyboard demo unexpectedly ended the episode")
		return
	if state.terminated or state.truncated:
		running = _accept(host.reset({}))
	if smoke and steps == SMOKE_STEPS:
		if not saw_sustained_drift or not saw_drift_dust or not saw_drift or peak_speed < 5.0 or minimum_upright < 0.99 or maximum_turn < 0.1:
			_fail("Arcade handling failed: peak speed %.2f, upright %.3f, turn %.3f" % [peak_speed, minimum_upright, maximum_turn])
			return
		if not _has_observation_sizes(observation, keys) or not saw_velocity:
			_fail("Race track smoke: missing composed observations or vehicle motion")
			return
		if not _accept(host.reset({})):
			return
		if car.linear_velocity != Vector3.ZERO or car.engine_force != 0.0 or car.steering != 0.0 or car.brake != 0.0:
			_fail("Race track smoke: reset did not clear physics and controls")
			return
		print("RACE_TRACK_SMOKE_OK: %d steps, peak %.2f m/s, upright %.3f, turn %.2f rad; brake drift and dust emission, native composition and reset verified" % [SMOKE_STEPS, peak_speed, minimum_upright, maximum_turn])
		get_tree().quit(0)


func _has_observation_sizes(observation: Dictionary, keys: Array) -> bool:
	if observation.size() != OBSERVATION_SIZES.size():
		return false
	for index in OBSERVATION_SIZES.size():
		if observation[keys[index]].size() != OBSERVATION_SIZES[index]:
			return false
	return true


func _fail(message: String) -> void:
	push_error(message)
	get_tree().quit(1)
