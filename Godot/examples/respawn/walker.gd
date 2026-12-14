# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

# One walker on the line 0..LAST. It observes its own position as Discrete(7)
# and acts with Discrete(3): 0 = back, 1 = stay, 2 = forward.
extends ScholaAgent

const LAST := 6
const START := 3

var position := START
# Position before this step's action, so the environment can reward progress.
var previous_position := START
# Actions taken since this walker was born.
var age := 0


func _observe() -> Variant:
	return position


func _act(action: Variant) -> void:
	previous_position = position
	position = clampi(position + int(action) - 1, 0, LAST)
	age += 1


func fell() -> bool:
	return position == 0


func reached_goal() -> bool:
	return position == LAST
