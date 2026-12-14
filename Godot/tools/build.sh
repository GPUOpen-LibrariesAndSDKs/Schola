#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# Ensure the repo venv exists, install Godot build deps, then compile the extensions.
# Usage (from anywhere):
#   ./Godot/tools/build.sh
#   ./Godot/tools/build.sh unit_tests
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GODOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${GODOT_DIR}/.." && pwd)"
VENV="${REPO_ROOT}/.venv"

cd "${REPO_ROOT}"

if [[ ! -d "${GODOT_DIR}/godot-cpp/SConstruct" && ! -f "${GODOT_DIR}/godot-cpp/SConstruct" ]]; then
	echo "godot-cpp is missing. Run: git submodule update --init --recursive" >&2
	exit 1
fi

if [[ ! -d "${VENV}" ]]; then
	echo "Creating ${VENV}"
	python3 -m venv "${VENV}"
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

python -m pip install --quiet --require-hashes -r "${GODOT_DIR}/requirements.txt"

if command -v nproc >/dev/null 2>&1; then
	JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
	JOBS="$(sysctl -n hw.logicalcpu)"
else
	JOBS=4
fi

# Build for the host. On macOS, name the architecture: godot-cpp defaults to a
# universal build, but the committed gRPC package is arm64 only.
case "$(uname -s)" in
Linux)
	HOST_ARGS=(platform=linux)
	;;
Darwin)
	case "$(uname -m)" in
	arm64) HOST_ARGS=(platform=macos arch=arm64) ;;
	*) HOST_ARGS=(platform=macos arch="$(uname -m)") ;;
	esac
	;;
*)
	echo "build.sh supports Linux and macOS hosts. On Windows, run scons with platform=windows from a Visual Studio developer shell." >&2
	exit 1
	;;
esac

# Arguments after the defaults win, so callers can still pass target=, arch=, etc.
exec scons -C "${GODOT_DIR}" "${HOST_ARGS[@]}" target=template_debug -j"${JOBS}" "$@"
