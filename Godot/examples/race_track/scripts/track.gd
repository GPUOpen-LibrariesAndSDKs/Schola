# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
class_name RaceTrackPath
extends Path3D

const START_OFFSET_AHEAD := 4.0
const LANE := 2.5
const LANES: Array[float] = [LANE, 0.0, -LANE]
const ROAD_HALF_WIDTH := 5.5
const START_CLEAR_AHEAD := 30.0
const START_CLEAR_BEHIND := 10.0
const OBSTACLE_SPACING := 25.0
const GATE_SPACING := Vector2(20.0, 26.0)
const CLEAR_AFTER_START := 45.0
const CLEAR_BEFORE_START := 15.0
const CLEAR_BEFORE_JUMP := 30.0
const CLEAR_AFTER_JUMP := 45.0
const PLACEMENT_ATTEMPTS := 20
const SPARSE_SINGLES := Vector2i(0, 2)
const LIGHT_THRESHOLD := 0.2
const LIGHT_SINGLES := Vector2i(3, 8)
const BUSY_THRESHOLD := 0.65
const BUSY_SINGLES := Vector2i(6, 10)
const BUSY_CLUSTERS := Vector2i(0, 1)
const DENSE_THRESHOLD := 0.9
const DENSE_SINGLES := Vector2i(8, 12)
const DENSE_CLUSTERS := Vector2i(1, 2)
const WALL_SEGMENT_LENGTH := 1.5
const WALL_THICKNESS := 0.5
const WALL_HEIGHT := 1.2
const WALL_OVERLAP := 0.15
const OBSTACLE_GROUP := &"obstacle"
const WALL_GROUP := &"wall"
const OFFSET_META := "track_offset"
const SIDE_META := "track_side"

@export var obstacles := PackedVector2Array()
@export var obstacle_size := Vector3(2.5, 1.0, 1.0)
@export var jumps := PackedFloat32Array()
@export var jump_size := Vector3(10.0, 1.4, 6.0)

var map_obstacles := PackedVector2Array()
var _obstacle_bodies: Array[StaticBody3D] = []
var _obstacle_shape: BoxShape3D
var _obstacle_mesh: BoxMesh


static func find_for(node: Node) -> RaceTrackPath:
	var tracks := node.get_tree().get_nodes_in_group("race_track")
	var ancestor := node.get_parent()
	while ancestor != null:
		for track in tracks:
			if ancestor.is_ancestor_of(track):
				return track
		ancestor = ancestor.get_parent()
	return null


func progress_of(global_point: Vector3) -> float:
	return curve.get_closest_offset(to_local(global_point))


func center_at(offset: float) -> Vector3:
	return to_global(curve.sample_baked(clampf(offset, 0.0, curve.get_baked_length())))


func direction_at(offset: float) -> Vector3:
	var start := clampf(offset, 0.0, curve.get_baked_length() - 1.0)
	return (center_at(start + 1.0) - center_at(start)).normalized()


## Returns the signed shortest distance, wrapping across the start/finish line.
func offset_between(from_offset: float, to_offset: float) -> float:
	var length := curve.get_baked_length()
	return wrapf(to_offset - from_offset, -length * 0.5, length * 0.5)


func distance_from_center(global_point: Vector3) -> float:
	return global_point.distance_to(center_at(progress_of(global_point)))


func start_transform() -> Transform3D:
	var forward := direction_at(0.0)
	var start := center_at(0.0) + forward * START_OFFSET_AHEAD + Vector3.UP
	return Transform3D(Basis.looking_at(-forward, Vector3.UP), start)


func transform_at(offset: float) -> Transform3D:
	var forward := direction_at(offset)
	return Transform3D(Basis.looking_at(-forward, Vector3.UP), center_at(offset) + Vector3.UP)


func is_clear(offset: float) -> bool:
	var blocked := Array(jumps)
	for obstacle in obstacles:
		blocked.append(obstacle.x)
	for start in blocked:
		if is_near(start, offset, START_CLEAR_AHEAD, START_CLEAR_BEHIND):
			return false
	return true


## Checks an ahead/behind window while wrapping across the start/finish line.
func is_near(point: float, offset: float, ahead: float, behind: float) -> bool:
	var length := curve.get_baked_length()
	var gap := fposmod(point - offset, length)
	return gap < ahead or gap > length - behind


func _ready() -> void:
	_build_walls()
	_make_obstacle_parts()
	map_obstacles = obstacles
	set_obstacles(obstacles)
	_add_jumps()


## Sample both edges into solid walls; width stays in metres when course points shrink.
func _build_walls() -> void:
	var walls := StaticBody3D.new()
	walls.name = "TrackWalls"
	walls.add_to_group(WALL_GROUP)
	add_child(walls)
	var length := curve.get_baked_length()
	var segments := ceili(length / WALL_SEGMENT_LENGTH)
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.55, 0.58, 0.62)
	for side in [-1.0, 1.0]:
		for index in segments:
			var a := _edge(length * index / segments, side)
			var b := _edge(length * (index + 1) / segments, side)
			var size := Vector3(WALL_THICKNESS, WALL_HEIGHT, a.distance_to(b) + WALL_OVERLAP)
			var pose := Transform3D(Basis.looking_at((b - a).normalized(), Vector3.UP), (a + b) * 0.5 + Vector3.UP * WALL_HEIGHT * 0.5)
			var shape := BoxShape3D.new()
			shape.size = size
			var collision := CollisionShape3D.new()
			collision.shape = shape
			collision.transform = pose
			walls.add_child(collision)
			var mesh := BoxMesh.new()
			mesh.size = size
			var visual := MeshInstance3D.new()
			visual.mesh = mesh
			visual.material_override = material
			visual.transform = pose
			walls.add_child(visual)


func _add_jumps() -> void:
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.95, 0.8, 0.1)
	var ramp := PrismMesh.new()
	ramp.left_to_right = 1.0
	ramp.size = Vector3(jump_size.z, jump_size.y, jump_size.x)
	ramp.material = material
	var shape := ramp.create_convex_shape()
	var turn := Transform3D(Basis(Vector3.UP, -PI * 0.5), Vector3.UP * jump_size.y * 0.5)
	for offset in jumps:
		var forward := direction_at(offset)
		var body := StaticBody3D.new()
		add_child(body)
		body.global_transform = Transform3D(Basis.looking_at(-forward, Vector3.UP), center_at(offset))
		var collision := CollisionShape3D.new()
		collision.shape = shape
		collision.transform = turn
		body.add_child(collision)
		var visual := MeshInstance3D.new()
		visual.mesh = ramp
		visual.transform = turn
		body.add_child(visual)


func set_obstacles(layout: PackedVector2Array) -> void:
	obstacles = layout
	while _obstacle_bodies.size() < layout.size():
		_obstacle_bodies.append(_new_obstacle())
	for index in _obstacle_bodies.size():
		var body := _obstacle_bodies[index]
		set_solid(body, index < layout.size())
		if body.visible:
			_move_obstacle(body, layout[index].x, layout[index].y)


static func set_solid(body: CollisionObject3D, solid: bool) -> void:
	body.visible = solid
	body.collision_layer = 1 if solid else 0
	body.collision_mask = 1 if solid else 0


func random_obstacle_layout(rng: RandomNumberGenerator) -> PackedVector2Array:
	var layout := PackedVector2Array()
	var density := rng.randf()
	var singles := rng.randi_range(SPARSE_SINGLES.x, SPARSE_SINGLES.y)
	var clusters := 0
	if density >= DENSE_THRESHOLD:
		singles = rng.randi_range(DENSE_SINGLES.x, DENSE_SINGLES.y)
		clusters = rng.randi_range(DENSE_CLUSTERS.x, DENSE_CLUSTERS.y)
	elif density >= BUSY_THRESHOLD:
		singles = rng.randi_range(BUSY_SINGLES.x, BUSY_SINGLES.y)
		clusters = rng.randi_range(BUSY_CLUSTERS.x, BUSY_CLUSTERS.y)
	elif density >= LIGHT_THRESHOLD:
		singles = rng.randi_range(LIGHT_SINGLES.x, LIGHT_SINGLES.y)
	var length := curve.get_baked_length()
	for cluster in clusters:
		for attempt in PLACEMENT_ATTEMPTS:
			var candidate := PackedVector2Array()
			var offset := rng.randf() * length
			var open := LANE if rng.randf() < 0.5 else -LANE
			for gate in rng.randi_range(2, 4):
				for side in LANES:
					if side != open:
						candidate.append(Vector2(fposmod(offset, length), side))
				open = -open
				offset += rng.randf_range(GATE_SPACING.x, GATE_SPACING.y)
			if _fits(candidate, layout):
				layout.append_array(candidate)
				break
	for single in singles:
		for attempt in PLACEMENT_ATTEMPTS:
			var candidate := PackedVector2Array([Vector2(rng.randf() * length, LANES[rng.randi_range(0, LANES.size() - 1)])])
			if _fits(candidate, layout):
				layout.append_array(candidate)
				break
	return layout


func _fits(candidate: PackedVector2Array, layout: PackedVector2Array) -> bool:
	var length := curve.get_baked_length()
	for obstacle in candidate:
		if obstacle.x < CLEAR_AFTER_START or obstacle.x > length - CLEAR_BEFORE_START:
			return false
		for jump in jumps:
			if is_near(jump, obstacle.x, CLEAR_BEFORE_JUMP, CLEAR_AFTER_JUMP):
				return false
		for other in layout:
			if absf(offset_between(obstacle.x, other.x)) < OBSTACLE_SPACING:
				return false
	return true


func _move_obstacle(body: StaticBody3D, offset: float, side: float) -> void:
	var forward := direction_at(offset)
	body.global_transform = Transform3D(Basis.looking_at(-forward, Vector3.UP), center_at(offset) + Vector3.UP.cross(forward).normalized() * side + Vector3.UP * obstacle_size.y * 0.5)
	body.set_meta(OFFSET_META, offset)
	body.set_meta(SIDE_META, side)


func add_obstacle(offset: float, side: float) -> StaticBody3D:
	var body := _new_obstacle()
	_move_obstacle(body, offset, side)
	return body


func _make_obstacle_parts() -> void:
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.95, 0.45, 0.1)
	_obstacle_mesh = BoxMesh.new()
	_obstacle_mesh.size = obstacle_size
	_obstacle_mesh.material = material
	_obstacle_shape = BoxShape3D.new()
	_obstacle_shape.size = obstacle_size


func _new_obstacle() -> StaticBody3D:
	var body := StaticBody3D.new()
	body.add_to_group(OBSTACLE_GROUP)
	add_child(body)
	var collision := CollisionShape3D.new()
	collision.shape = _obstacle_shape
	body.add_child(collision)
	var visual := MeshInstance3D.new()
	visual.mesh = _obstacle_mesh
	body.add_child(visual)
	return body


func _edge(offset: float, side: float) -> Vector3:
	var tangent := direction_at(offset)
	return curve.sample_baked(offset) + Vector3.UP.cross(tangent) * side * ROAD_HALF_WIDTH
