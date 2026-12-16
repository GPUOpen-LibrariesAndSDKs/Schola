# Grpc.Core (Editor-only)

Managed and native libraries for Unity-hosted `GymService` (`GrpcTrainingServer`), the only training transport.
These binaries are tracked in git (see `.gitignore` exceptions); `.meta` files alone are not enough for CI or Package Manager.

| Package | Version |
| --- | --- |
| Google.Protobuf | 3.28.3 |
| Grpc.Core / Grpc.Core.Api | 2.46.6 (last Grpc.Core release) |
| System.Runtime.CompilerServices.Unsafe | 6.0.0 (Google.Protobuf dependency, netstandard2.0) |

Native `grpc_csharp_ext` binaries are enabled for the **Editor** on Windows x64, Linux x64, and macOS Intel/Apple Silicon. The macOS plugin is a universal x86_64 + arm64 library; native Apple Silicon Unity does not require Rosetta. Its existing `Native/osx-x64/` path and Unity GUID are retained for compatibility.

Inside Unity, Grpc.Core loads the native library with `DllImport("grpc_csharp_ext")`, so each file keeps that base name (`libgrpc_csharp_ext.so`, `libgrpc_csharp_ext.dylib`, `grpc_csharp_ext.dll`) rather than the NuGet `.x64` names. Unity allows only one Editor plugin per name, so add at most one binary per OS (Linux arm64 is left out for that reason).

Player / IL2CPP support is out of scope for this first drop. `AMD.Schola.Training.Grpc` uses the `UNITY_EDITOR` define constraint so it is excluded from players while its `GrpcTrainingServer` MonoBehaviour remains attachable in Editor scenes. An `includePlatforms: ["Editor"]` assembly marks MonoBehaviours as editor scripts and prevents attaching them. `AMD.Schola.Training.Generated` is Editor-only, so player builds do not require these plugins and do not include a training server.

The Unsafe binary comes from the official NuGet `System.Runtime.CompilerServices.Unsafe` 6.0.0 package, `lib/netstandard2.0`, verified against NuGet's SHA512 package hash. Its PluginImporter is enabled only for the Editor, matching the other managed gRPC dependencies. Without it, Unity refuses to load Google.Protobuf and the training assemblies, and Test Runner can silently omit the training tests.

## Reproduce the macOS universal plugin

The managed Grpc.Core version remains **2.46.6**. The ARM64 slice is built from
gRPC **v1.46.6**, full commit `18dda3c586b2607d8daead6b97922e59d867bb7d`,
whose CMake configuration declares C# version 2.46.6. Dependencies use that
commit's pinned submodules and are statically linked. The x86_64 slice comes
from the previously shipped official Grpc.Core artifact; only its ad-hoc code
signature changes when signing the combined library. Licenses and notices are
in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

From the repository root on macOS with Xcode command line tools, CMake and Ninja
on PATH:

```sh
.github/scripts/build_grpc_macos.sh --work-dir /tmp/schola-grpc-macos
```

The script uses the checksum-verified original Intel artifact from repository
history (or the same pinned GitHub commit for shallow checkouts). To supply it
locally, pass `--x64-input /path/to/original.dylib`. Use `--output /tmp/plugin.dylib`
to inspect a build without replacing the package plugin. The script verifies
both architectures, all 101 `grpcsharp_*` ABI exports, ad-hoc signing, and
system-only dynamic dependencies. It prints source/dependency revisions,
toolchain versions and the final checksum. The identity macro `fdopen=fdopen`
avoids an old zlib classic-Mac header branch conflicting with current Apple
SDK headers; no upstream source patch is applied.

Shipped artifact provenance:

- Apple clang 21.0.0 (`clang-2100.4.1.1`), macOS SDK 27.2, ARM64 deployment target 11.0.
- CMake 4.5.1, Ninja 1.13.2.
- Original Intel SHA256: `63bc27c2149f56d299da77a36b5ebce66962521a62137dcbd0b2067a86d422c2`.
- Universal SHA256: `dbb99bf3f45201c1fe5dad7826fd37e7dabc2d8f0f10cc70dd832b2217d04dd2`.

Compiler versions and build paths can change rebuilt checksums. Verify the
recorded ABI and dependencies as well as the file hash. Restart Unity after
replacing a native plugin: a loaded native library remains loaded for the
Editor session. A missing or incompatible plugin produces a repair message;
older x64-only package versions can use an Intel Editor under Rosetta as a fallback.
