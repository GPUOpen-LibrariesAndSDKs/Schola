# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
extends RefCounted

const DIRECTORY := "res://tests/inference/fixtures/"


static func path(file: String) -> String:
	return DIRECTORY + file


static func policy(file: String) -> ScholaOnnxPolicy:
	var result := ScholaOnnxPolicy.new()
	result.model_path = path(file)
	return result
