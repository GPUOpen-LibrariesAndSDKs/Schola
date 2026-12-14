# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends Node3D

const OFF := Color(0.4, 0.04, 0.04)
const ON := Color(1.0, 0.08, 0.05)
const OFF_ENERGY := 0.2
const ON_ENERGY := 4.0

@export var threshold := 1.0

@onready var car: ArcadeVehicle = get_parent()
@onready var glow: OmniLight3D = $Glow
var lit := false
var _material := StandardMaterial3D.new()


func _ready() -> void:
	_material.emission_enabled = true
	_material.emission = ON
	for child in get_children():
		if child is MeshInstance3D:
			child.material_override = _material
	_apply()


func _process(_delta: float) -> void:
	var braking := car.brake > threshold
	if braking != lit:
		lit = braking
		_apply()


func _apply() -> void:
	_material.albedo_color = ON if lit else OFF
	_material.emission_energy_multiplier = ON_ENERGY if lit else OFF_ENERGY
	glow.visible = lit
