// Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.

#pragma once

#include "core/spaces/point.h"

namespace schola::testing {

inline float box_value(const Point &p_point) {
	return p_point.get_if<BoxPoint>()->values.at(0);
}

} // namespace schola::testing
