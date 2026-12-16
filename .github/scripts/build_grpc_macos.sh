#!/usr/bin/env bash
# Build the Grpc.Core 2.46.6 Unity plugin without changing managed dependencies.
set -euo pipefail

readonly GRPC_COMMIT=18dda3c586b2607d8daead6b97922e59d867bb7d
readonly X64_SHA256=63bc27c2149f56d299da77a36b5ebce66962521a62137dcbd0b2067a86d422c2
readonly BASE_COMMIT=9155885da3ddf07c5d7c37e345938c0ac0754279
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
plugin_path=Unity/com.amd.schola/Plugins/Grpc/Native/osx-x64/libgrpc_csharp_ext.dylib
work_dir=${TMPDIR:-/tmp}/schola-grpc-macos
output=$repo_root/$plugin_path
x64_input=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) work_dir=$2; shift 2 ;;
        --output) output=$2; shift 2 ;;
        --x64-input) x64_input=$2; shift 2 ;;
        *) echo "Usage: $0 [--work-dir DIR] [--output FILE] [--x64-input ORIGINAL_X64_DYLIB]" >&2; exit 2 ;;
    esac
done
[[ $(uname -s) == Darwin ]] || { echo 'Build on macOS with Xcode command line tools.' >&2; exit 1; }
for tool in git cmake ninja xcrun lipo otool nm shasum codesign; do command -v "$tool" >/dev/null; done
mkdir -p "$work_dir"
work_dir=$(cd "$work_dir" && pwd)
source_dir=$work_dir/source
build_dir=$work_dir/arm64
if [[ -z $x64_input ]]; then
    x64_input=$work_dir/original-x64.dylib
    # Always use the original upstream artifact, never a previously rebuilt slice.
    if git -C "$repo_root" cat-file -e "$BASE_COMMIT:$plugin_path" 2>/dev/null; then
        git -C "$repo_root" show "$BASE_COMMIT:$plugin_path" > "$x64_input"
    else
        curl -fL "https://raw.githubusercontent.com/csc301-2026-f/11-AMD-Schola/$BASE_COMMIT/$plugin_path" -o "$x64_input"
    fi
fi
[[ $(shasum -a 256 "$x64_input" | cut -d ' ' -f 1) == "$X64_SHA256" ]] || {
    echo 'The Intel input must be the checksum-verified original x64 plugin.' >&2; exit 1;
}
if [[ ! -d $source_dir/.git ]]; then
    git init "$source_dir"
    git -C "$source_dir" remote add origin https://github.com/grpc/grpc.git
    git -C "$source_dir" fetch --depth 1 origin "$GRPC_COMMIT"
fi
git -C "$source_dir" checkout --detach "$GRPC_COMMIT"
# CMake module providers use these exact gitlink revisions from GRPC_COMMIT.
git -C "$source_dir" submodule update --init --depth 1 \
    third_party/abseil-cpp third_party/boringssl-with-bazel third_party/cares/cares \
    third_party/protobuf third_party/re2 third_party/zlib
# CMake renames this tracked zlib input when generating its configured header.
if [[ ! -f $source_dir/third_party/zlib/zconf.h ]]; then
    git -C "$source_dir/third_party/zlib" restore --source=HEAD -- zconf.h
fi
git -C "$source_dir" diff --exit-code --ignore-submodules
git -C "$source_dir" submodule foreach --quiet 'git diff --exit-code'
# This old zlib mistakes modern Apple TARGET_OS_MAC headers for classic Mac OS.
# An identity macro keeps the SDK fdopen declaration and POSIX implementation intact.
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_C_FLAGS=-Dfdopen=fdopen \
    -DgRPC_BUILD_TESTS=OFF -DgRPC_BUILD_CODEGEN=OFF -DgRPC_INSTALL=OFF \
    -DBUILD_SHARED_LIBS=OFF
cmake --build "$build_dir" --target grpc_csharp_ext --parallel "${SCHOLA_BUILD_JOBS:-6}"
arm64_input=$build_dir/libgrpc_csharp_ext.dylib
lipo "$arm64_input" -verify_arch arm64
# Both versions must expose the same C# ABI, not merely share a filename.
nm -arch x86_64 -gU "$x64_input" | awk '{print $NF}' | sed -n '/^_grpcsharp_/p' | sort > "$work_dir/x64.exports"
nm -arch arm64 -gU "$arm64_input" | awk '{print $NF}' | sed -n '/^_grpcsharp_/p' | sort > "$work_dir/arm64.exports"
[[ -s $work_dir/arm64.exports ]]
diff -u "$work_dir/x64.exports" "$work_dir/arm64.exports"
combined=$work_dir/libgrpc_csharp_ext.universal.dylib
lipo -create "$x64_input" "$arm64_input" -output "$combined"
# Re-sign after lipo so the ARM64 image has a valid ad-hoc signature.
codesign --force --sign - "$combined"
for cpu in x86_64 arm64; do lipo "$combined" -verify_arch "$cpu"; done
codesign --verify --strict "$combined"
# The first line in each slice is the library's own install name, not a dependency.
for arch in x86_64 arm64; do
    dependencies=$(otool -arch "$arch" -L "$combined" | tail -n +3 | awk '{print $1}')
    while IFS= read -r dependency; do
        case "$dependency" in /usr/lib/*|/System/Library/*|'') ;; *) echo "Unexpected dependency: $dependency" >&2; exit 1 ;; esac
    done <<< "$dependencies"
done
mkdir -p "$(dirname "$output")"
cp "$combined" "$output"
printf 'gRPC source: %s\nOriginal x64 SHA256: %s\n' "$GRPC_COMMIT" "$X64_SHA256"
git -C "$source_dir" submodule status -- \
    third_party/abseil-cpp third_party/boringssl-with-bazel third_party/cares/cares \
    third_party/protobuf third_party/re2 third_party/zlib
xcrun clang --version
cmake --version | head -n 1
ninja --version
shasum -a 256 "$output"
echo 'Restart Unity before testing the rebuilt native plugin.'
