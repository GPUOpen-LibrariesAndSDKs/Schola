# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
class_name RaceTrackHud
extends RefCounted

const PANEL: StyleBoxFlat = preload("res://examples/race_track/scenes/hud_panel.tres")
const MUTED := Color(1.0, 1.0, 1.0, 0.7)
const GREEN := Color(0.3, 0.85, 0.4)


static func draw_panel(control: Control, title: String) -> void:
	control.draw_style_box(PANEL, Rect2(Vector2.ZERO, control.size))
	control.draw_string(control.get_theme_default_font(), Vector2(14.0, 26.0), title, HORIZONTAL_ALIGNMENT_LEFT, -1.0, 14, MUTED)
