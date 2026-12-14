# Installing and distributing the Godot plugin

Schola for Godot is a native plugin installed into a Godot project. It is distributed through two channels, dev and release, each with its own destination and choice of revision.

## Channels and package contents

| Channel      | Trigger                                                                | Destination                                                                                                                 | Revision                                         |
| ------------ | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Dev          | Push to `main`; required PR checks also build candidate packages       | Successful [Godot CI run](../../.github/workflows/godot.yml), under Artifacts                                              | The run's source commit, recorded in `BUILD.txt` |
| Release/prod | A maintainer runs the [release workflow](#publish-a-release) on `main` | [GitHub releases](https://github.com/GPUOpen-LibrariesAndSDKs/Schola/releases) tagged `godot-v*`                            | The commit the release tag points to             |

The reusable `godot-packages.yml` builds the packaged extensions in debug and release configurations, extracts the archive into a clean project, and verifies the native classes load with the pinned Godot editor. Upload occurs after this check succeeds. The release workflow publishes only archives that passed this check.

Archives are named:

- `Schola-Godot-windows-x86_64.zip`
- `Schola-Godot-linux-x86_64.zip`
- `Schola-Godot-macos-arm64.zip`

Each contains:

```text
addons/schola/
  plugin.cfg                 Editor plugin entry
  schola.gdextension         Runtime extension descriptor
  schola_plugin.gd           Editor dock
  space_inspector.gd         Resource Inspector
  components/                Reusable sensors, actuators, and shaders
  ui/                        Episode monitor
  bin/<platform>/            Debug/release runtime and ONNX Runtime library
licenses/onnxruntime/         ONNX Runtime license and third-party notices
licenses/godot-cpp/           godot-cpp license
LICENSE.txt                  Schola license
INSTALL.md                   This guide
BUILD.txt                    Source commit, platform, architecture, package scope
```

Each ZIP also includes:

```text
addons/schola_training/
  schola_training.gdextension  Registers ScholaTrainingConnector
  bin/<platform>/              Debug/release training libraries with static gRPC
python/                        Schola wheel from the same commit
licenses/grpc/                 gRPC and bundled dependency notices
```

The pinned prebuilt gRPC packages and the Python training workflow cover Windows x86_64, Linux x86_64, and macOS arm64. The ZIPs leave out the Godot editor, Python interpreter, and trainer dependencies such as PyTorch, Stable-Baselines3, and Ray. Install Godot and Python separately, then install the trainer extra you use. The training libraries already contain native gRPC and Protocol Buffers, so the headers, static archives, and code generators are only needed for source builds. Example scenes, policies, and tests live in the repository so developers can choose what to add to their own projects.

## Install into your project

1. Use Godot 4.7.2 and download the archive matching your operating system and CPU. When downloading from Actions, extract the artifact wrapper first to obtain the plugin ZIP.
2. Close Godot. Extract the plugin ZIP outside your project, then copy `addons/schola/` into your project's `addons/`. Keep `LICENSE.txt`, `licenses/`, and `BUILD.txt` with your distribution records.
3. On macOS, clear the download quarantine before opening the project, as described below.
4. Open the project. Godot imports `schola.gdextension` and loads the platform's debug runtime. Enable **AMD Schola** under **Project Settings > Plugins** to show the Schola dock and Inspector tools.
5. Confirm native types such as `ScholaEnvironment`, `ScholaAgent`, and `ScholaOnnxPolicy` are available. Follow the repository README's workflows to create an environment or run an ONNX policy.

## Train from a package

1. With Godot closed, also copy `addons/schola_training/` into your project's `addons/`. Install and update both addons from the same ZIP. On macOS, clear its quarantine flag too (see below).
2. In an active Python 3.12 virtual environment, run the command below from the extracted ZIP directory. Replace `<wheel-filename>` with the filename in `python/`. Use `[rllib]` in place of `[sb3]` for RLlib. Pip installs the selected trainer and other Python dependencies.

   ```sh
   python -m pip install "./python/<wheel-filename>.whl[sb3]"
   ```

3. Add `ScholaTrainingConnector` to your training scene, run the scene, then connect the Python trainer as described in [Train with Python](../README.md#train-with-python). The packaged binaries and wheel replace the source build and editable install steps in that guide.

To update, close Godot and replace the installed addon directories with the ones from the new archive. If you train, upgrade the wheel in the same Python environment with `pip install --force-reinstall --no-deps` and the new wheel path, then run the install command with your trainer extra to resolve any dependency changes. Retain the previous ZIP and `BUILD.txt` to roll back. Preserve your environment scenes and models outside the addon directories.

### macOS: Gatekeeper and quarantine

The macOS arm64 package needs macOS 14 or newer, the minimum of the bundled ONNX Runtime. Its libraries are not signed or notarized. When a browser downloads the ZIP, macOS can mark every extracted file with the `com.apple.quarantine` attribute. Gatekeeper may then refuse to load the native libraries, typically when Godot is opened from Finder rather than from a terminal with developer-tool access. Godot then reports that the library could not be opened, and the Schola types are missing. After copying the addons, and again after each update, run this from your project directory:

```sh
xattr -dr com.apple.quarantine addons/schola addons/schola_training
```

Skip `addons/schola_training` if you installed only the runtime. The command removes the download flag only from these addon files. It does not change Gatekeeper's settings for anything else. Packages you build yourself are never quarantined.

## Export a game

Include the runtime descriptor, matching release library, ONNX Runtime dependency, component scripts used by your scenes, and policy model. The descriptor declares the native dependency for Godot's exporter. Include `.onnx` files in the export preset's non-resource include filter if Godot does not select them automatically. Exclude `addons/schola_training/` and training-only scenes from an inference-only game.

The package check establishes clean-project runtime loading. It does not certify every user's exported game, renderer, camera configuration, or trained policy; verify your own export on its target platform.

## Build and test a package locally

From a source checkout on Linux x86_64, install the native dependencies and build both configurations with the [supported toolchain](../README.md#supported-toolchain):

```sh
python Godot/tools/setup_onnxruntime.py
python Godot/tools/setup_grpc.py
scons -C Godot schola schola_training platform=linux target=template_debug
scons -C Godot schola schola_training platform=linux target=template_release
python Godot/tools/package_plugin.py --platform linux --arch x86_64 --output Godot/build/Schola-Godot-linux-x86_64.zip
```

Use `platform=windows` on Windows and `platform=macos arch=arm64` on macOS. The packager uses `pip wheel --no-deps` to build the Python wheel. Match the packager arguments to the build. Inspect the resulting archive and install it into a separate clean project before distributing it. CI automates the native installation check for each package platform.

## Publish a release

The [release workflow](../../.github/workflows/release.yml) publishes versioned releases. You need write access to the repository.

1. Open **Publish release** under the repository's Actions tab and choose **Run workflow**.
2. Keep the branch on `main`. Enter a new tag, `godot-v<major>.<minor>.<patch>` such as `godot-v1.0.0`, and optionally a title. The `godot-` prefix keeps Godot releases apart from the Unreal plugin's `v<major>.<minor>.<patch>` releases, and Godot releases are never marked as the repository's Latest release. The title defaults to the tag.
3. To check a release first, tick **dry_run**. The workflow then builds and load-tests the packages and checks the tag, but creates no tag or release; the run summary lists what it would publish.
4. Run it again without **dry_run** to publish. The workflow builds and load-tests all three packages with `godot-packages.yml`, tags the current `main` commit, and attaches the three ZIPs to a new GitHub release. If a run fails partway, rerun it: the rerun uploads only the missing packages.

Before building, the workflow rejects any other tag format, a tag that shares a name with a branch, and a tag that already points to another commit ([`release-tag.sh`](../../.github/scripts/release-tag.sh)). Publish a new tag for each release, so users can roll back to an earlier one.

## Troubleshooting

- **Missing native classes:** check Godot version, platform/architecture, the extension descriptor, and that the complete `bin/<platform>/` directory was copied. Read the editor's first native-library error before investigating scene scripts.
- **Missing ONNX Runtime:** restore the complete plugin package; copying only the Schola native library is insufficient.
- **macOS says a library cannot be opened or its developer cannot be verified:** clear the quarantine flag as described in [macOS: Gatekeeper and quarantine](#macos-gatekeeper-and-quarantine), then restart Godot. Do not approve the libraries one at a time in System Settings; there are several, and each update brings new copies.
- **Missing training connector:** check that both addon directories were installed from the same ZIP. Use a current ZIP if yours predates training support on your platform.
- **Model does not load:** check that the file exists and matches the agent's effective observation/action spaces, including stacking and recurrent state. Read the model-loading diagnostic.
- **Python cannot connect:** start the training scene first, use the same localhost port in Python and Godot, and connect within `start_timeout_sec`. See [training configuration](../README.md#train-with-python).
- **Headless import crashes after completing:** the known Godot first-import shutdown issue can require a retry. CI retries the known crash codes up to three times and fails persistent errors.
- **Actions artifact expired:** use the package from the newest `godot-v*` [release](https://github.com/GPUOpen-LibrariesAndSDKs/Schola/releases), or select a newer successful dev run. Keep the package's `BUILD.txt` when reporting an installation issue.
