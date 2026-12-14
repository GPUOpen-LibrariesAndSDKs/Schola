# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends Control

const BRAKE := Color(0.95, 0.3, 0.25)
const MARK := Color(1.0, 0.7, 0.2)
const EMPTY := Color(1.0, 1.0, 1.0, 0.15)
const STEER_X := 62.0
const BRAKE_X := 140.0
const GAS_X := 192.0
const DIVIDER_X := 222.0
const SPEED_X := 261.0
const WHEEL_Y := 84.0
const SPEED_Y := 100.0
const BAR_TOP := 46.0
const BAR_HEIGHT := 76.0
const DIVIDER_BOTTOM := 166.0
const LABEL_Y := 144.0
const VALUE_Y := 162.0

@export var controls_path: NodePath
@onready var controls: RaceTrackControls = get_node(controls_path)
@onready var car: ArcadeVehicle = controls.get_node(controls.body_path)


func _process(_delta: float) -> void:
	queue_redraw()


func _draw() -> void:
	var steering := clampf(controls.action[0], -1.0, 1.0)
	var pedal := clampf(controls.action[1], -1.0, 1.0)
	var font := get_theme_default_font()
	RaceTrackHud.draw_panel(self, "AGENT ACTIONS")
	var center := Vector2(STEER_X, WHEEL_Y)
	var turn := steering * PI * 0.5
	draw_arc(center, 34.0, 0.0, TAU, 48, Color.WHITE, 7.0, true)
	draw_arc(center, 34.0, turn - PI * 0.5 - 0.25, turn - PI * 0.5 + 0.25, 8, MARK, 7.0, true)
	for spoke in [0.0, PI * 0.5, PI]:
		draw_line(center, center + Vector2.from_angle(spoke + turn) * 32.0, Color.WHITE, 5.0, true)
	draw_circle(center, 9.0, Color.WHITE)
	var percent := roundi(absf(steering) * 100.0)
	var direction := "" if percent == 0 else ("LEFT " if steering < 0.0 else "RIGHT ")
	_label(font, STEER_X, "STEER", direction + "%d%%" % percent)
	_pedal(font, BRAKE_X, maxf(-pedal, 0.0), BRAKE, "BRAKE")
	_pedal(font, GAS_X, maxf(pedal, 0.0), RaceTrackHud.GREEN, "GAS")
	draw_line(Vector2(DIVIDER_X, BAR_TOP), Vector2(DIVIDER_X, DIVIDER_BOTTOM), EMPTY, 2.0)
	draw_string(font, Vector2(DIVIDER_X, SPEED_Y), str(roundi(car.speed_kmh())), HORIZONTAL_ALIGNMENT_CENTER, 78.0, 34)
	_label(font, SPEED_X, "SPEED", "km/h")


func _pedal(font: Font, x: float, amount: float, color: Color, title: String) -> void:
	draw_rect(Rect2(x - 15.0, BAR_TOP, 30.0, BAR_HEIGHT), EMPTY)
	draw_rect(Rect2(x - 15.0, BAR_TOP + BAR_HEIGHT - BAR_HEIGHT * amount, 30.0, BAR_HEIGHT * amount), color)
	_label(font, x, title, "%d%%" % roundi(amount * 100.0))


func _label(font: Font, x: float, title: String, value: String) -> void:
	draw_string(font, Vector2(x - 50.0, LABEL_Y), title, HORIZONTAL_ALIGNMENT_CENTER, 100.0, 12, RaceTrackHud.MUTED)
	draw_string(font, Vector2(x - 50.0, VALUE_Y), value, HORIZONTAL_ALIGNMENT_CENTER, 100.0, 14)
