# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

# The respawn example with its safety rule turned off: a walker may be born in a
# step where every other walker finishes. The example never does this, because
# RLlib then stops training. respawn_last_walker.gd uses this script so that
# check_trainers.py respawn-limitation can still reproduce that RLlib limitation.
extends "res://examples/respawn/respawn_environment.gd"


func _has_survivor() -> bool:
	return true
