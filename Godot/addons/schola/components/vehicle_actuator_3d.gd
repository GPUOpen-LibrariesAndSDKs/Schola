# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
@tool
class_name ScholaVehicleActuator3D
extends ScholaActuator

enum PedalMode { SIGNED, SEPARATE, NONE }

const TOP_SPEED_EXPONENT := 4.0
const STEERING_FRACTION_FLOOR := 0.05

## Drives a VehicleBody3D from normalized actions, in this order: steering [-1, 1]
## when has_steering, then the pedal values selected by pedal_mode.
@export var has_steering := true:
	set(value):
		has_steering = value
		_refresh_space()
## Signed: one [-1, 1] value, positive throttle and negative brake.
## Separate: throttle [0, 1] then brake [0, 1], so both can be pressed together.
## None: the policy only steers; throttle and brake stay at zero.
@export var pedal_mode: PedalMode = PedalMode.SIGNED:
	set(value):
		pedal_mode = value
		_refresh_space()
@export var controls_scale: float = 1.0
@export var maximum_steering_degrees: float = 40.0
@export var maximum_engine_force: float = 7500.0
@export var maximum_brake: float = 30.0
@export var steering_rise_rate: float = 2.5
@export var steering_fall_rate: float = 5.0
@export var pedal_rise_rate: float = 6.0
@export var pedal_fall_rate: float = 10.0
## Steering sign depends on the vehicle orientation and wheel setup.
@export_enum("Negative:-1", "Positive:1") var steering_sign: int = -1
## Zero disables speed-sensitive steering / the engine speed cap.
@export var steering_speed_reference: float = 0.0
@export_range(STEERING_FRACTION_FLOOR, 1.0) var minimum_steering_fraction: float = 0.25
@export var top_speed: float = 0.0
@export var body_path: NodePath
var _steering := 0.0
var _throttle := 0.0
var _brake := 0.0


func _init() -> void:
	_refresh_space()


func get_action_count() -> int:
	var pedals := 0
	if pedal_mode == PedalMode.SIGNED:
		pedals = 1
	elif pedal_mode == PedalMode.SEPARATE:
		pedals = 2
	return int(has_steering) + pedals


func _refresh_space() -> void:
	var low := PackedFloat32Array()
	var high := PackedFloat32Array()
	if has_steering:
		low.append(-1.0)
		high.append(1.0)
	if pedal_mode == PedalMode.SIGNED:
		low.append(-1.0)
		high.append(1.0)
	elif pedal_mode == PedalMode.SEPARATE:
		low.append_array(PackedFloat32Array([0.0, 0.0]))
		high.append_array(PackedFloat32Array([1.0, 1.0]))
	var box := ScholaBoxSpace.new()
	box.shape = PackedInt32Array([low.size()])
	box.low = low
	box.high = high
	space = box
	update_configuration_warnings()


func _validate_property(property: Dictionary) -> void:
	if property.name == "space":
		property.usage = PROPERTY_USAGE_EDITOR | PROPERTY_USAGE_READ_ONLY


func reset() -> void:
	_steering = 0.0
	_throttle = 0.0
	_brake = 0.0
	_apply()


func _act(action: Variant) -> void:
	var values: PackedFloat32Array = action
	var index := 0
	var steering := 0.0
	if has_steering:
		steering = _scaled(values[0], -1.0)
		index = 1
	var throttle := 0.0
	var brake := 0.0
	if pedal_mode == PedalMode.SIGNED:
		var pedal := clampf(values[index], -1.0, 1.0) * controls_scale
		throttle = clampf(pedal, 0.0, 1.0)
		brake = clampf(-pedal, 0.0, 1.0)
	elif pedal_mode == PedalMode.SEPARATE:
		throttle = _scaled(values[index], 0.0)
		brake = _scaled(values[index + 1], 0.0)
	var delta := get_physics_process_delta_time()
	_steering = _approach(_steering, steering, steering_rise_rate, steering_fall_rate, delta)
	_throttle = _approach(_throttle, throttle, pedal_rise_rate, pedal_fall_rate, delta)
	_brake = _approach(_brake, brake, pedal_rise_rate, pedal_fall_rate, delta)
	_apply()


func _scaled(value: float, low: float) -> float:
	return clampf(clampf(value, low, 1.0) * controls_scale, low, 1.0)


func _apply() -> void:
	var car := get_node(body_path) as VehicleBody3D
	var speed := car.linear_velocity.length()
	var steering_fraction := 1.0
	if steering_speed_reference > 0.0:
		steering_fraction = lerpf(1.0, minimum_steering_fraction, clampf(speed / steering_speed_reference, 0.0, 1.0))
	var speed_limit := 1.0
	if top_speed > 0.0:
		speed_limit = clampf(1.0 - pow(speed / top_speed, TOP_SPEED_EXPONENT), 0.0, 1.0)
	car.steering = steering_sign * _steering * deg_to_rad(maximum_steering_degrees) * steering_fraction
	car.engine_force = _throttle * maximum_engine_force * speed_limit
	car.brake = _brake * maximum_brake


func _approach(current: float, target: float, rise_rate: float, fall_rate: float, delta: float) -> float:
	var rising := absf(target) > absf(current) and signf(target) * signf(current) >= 0.0
	return move_toward(current, target, (rise_rate if rising else fall_rate) * delta)


func _get_component_errors() -> PackedStringArray:
	var errors := PackedStringArray()
	if pedal_mode < PedalMode.SIGNED or pedal_mode > PedalMode.NONE:
		errors.append("pedal_mode must be Signed, Separate, or None.")
	if get_action_count() == 0:
		errors.append("Enable steering or choose a pedal mode.")
	var box := space as ScholaBoxSpace
	if box == null or box.shape != PackedInt32Array([get_action_count()]):
		errors.append("Vehicle space must match has_steering and pedal_mode.")
	if not is_finite(minimum_steering_fraction) or minimum_steering_fraction < STEERING_FRACTION_FLOOR or minimum_steering_fraction > 1.0:
		errors.append("minimum_steering_fraction must be between %s and 1." % STEERING_FRACTION_FLOOR)
	if steering_sign != -1 and steering_sign != 1:
		errors.append("steering_sign must be -1 or 1.")
	if not get_node_or_null(body_path) is VehicleBody3D:
		errors.append("body_path must reference a VehicleBody3D.")
	for value in [steering_speed_reference, top_speed, controls_scale, maximum_steering_degrees, maximum_engine_force, maximum_brake, steering_rise_rate, steering_fall_rate, pedal_rise_rate, pedal_fall_rate]:
		if not is_finite(value) or value < 0.0:
			errors.append("Vehicle gains, limits, and smoothing rates must be finite and nonnegative.")
			break
	return errors
