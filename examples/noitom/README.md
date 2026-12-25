<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Noitom G1 Teleop

## Reproduction guide

This example registers an external Isaac Lab task based on
`Isaac-PickPlace-Locomanipulation-G1-Abs-v0` and drives its upper-body action
pipeline from Noitom full-body mocap.

The `noitom_mocap` plugin reads Noitom Hybrid Data Server data through
MocapApi, converts each avatar update to the existing IsaacTeleop
`FullBodyPose` layout, and publishes it on tensor identifier `full_body`
inside an OpenXR tensor collection. The Python task consumes
that stream through the generic `FullBodyTracker()` with the `body.noitom`
vendor selected. Plugin launch defaults, including the HDS endpoint, live in
[`plugin.yaml`](../../src/plugins/noitom_mocap/plugin.yaml). The plugin defaults to TCP port `8001` and polls the SDK at 240 Hz.
The sender determines the motion frame rate. For Example 1, set `--host`
and `--port` in the manifest before installing. Example 2 overrides them at launch.

### Build

Run the build and recording commands from the Isaac Capture repository root.
Complete the
[source-build prerequisites](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html), then build the
optional plugin when you need Noitom support:

```bash
cmake -B build -DBUILD_PLUGIN_NOITOM_MOCAP=ON -DISAAC_TELEOP_PYTHON_VERSION=3.12
cmake --build build --target python_package python_wheel noitom_mocap_plugin --parallel
cmake --install build
uv venv --python 3.12 --seed .venv   # skip if .venv already runs 3.12; --clear switches it (deletes its packages)
source .venv/bin/activate
uv pip install "isaaccapture[cloudxr]==1.9+local" --find-links=./install/wheels/ --reinstall-package isaaccapture
```

Python 3.12 matches Isaac Lab 3.0, which Example 2 needs. The wheel installs
only on the Python it was built for, so use a 3.12 venv for Example 1 too.
For other builds, replace `1.9` with the first two numbers of `VERSION`. The venv and install lines follow
[Running an example](../README.md#running-an-example); activate the venv in
every terminal you run Example 1 from.

Run `cmake --install build` again whenever `plugin.yaml` changes so the updated
configuration is copied to `install/plugins/noitom_mocap/plugin.yaml`.

By default CMake fetches MocapApi from `https://github.com/pnmocap/MocapApi`.
For offline builds, pass `-DNOITOM_MOCAP_API_ROOT=/path/to/MocapApi`.

### Example 1: Record And Replay

Record uses a Noitom wrapper around `TeleopSession` so the Noitom plugin can be
launched and consumed through the `noitom_mocap` tensor collection without
changing the shared MCAP examples. Replay uses the existing generic full-body
MCAP script because the recording uses the standard `full_body` channel.

![Noitom full-body recording](assets/record.gif)

Install the example once, then record the Noitom full-body stream:

```bash
uv pip install -e ./examples/noitom
python -m isaaccapture_examples.noitom.record_noitom_full_body \
  10 recordings/noitom_full_body.mcap
```

The resulting MCAP uses the standard `core.FullBodyPoseRecord` schema and
the standard `full_body` channel, so the generic replay script can play it back:

![Noitom MCAP replay](assets/replay.gif)

```bash
uv pip install -e ./examples/mcap_record_replay --no-sources
python -m isaaccapture_examples.mcap_record_replay.replay_full_body \
  recordings/noitom_full_body.mcap
```

### Example 2: Teleop

![Noitom G1 live teleoperation](assets/teleop.gif)

#### Environment and installation

Tested with **Isaac Lab 3.0.0-beta2.patch1**, **Python 3.12** and the
**Isaac Capture 1.9** local wheel. The examples use `~/env_isaaclab` for
the Isaac Lab virtual environment, `~/IsaacLab` for Isaac Lab, `~/IsaacCapture`
for Isaac Capture and `~/SOMA-X` for the optional model SDK. Adjust these
paths to your installation. Use the same Isaac Lab
checkout for all `isaaclab_*` packages to avoid mixing releases.

Install the wheel and example once in the Isaac Lab environment. The
teleoperation bridge must import `isaaccapture` throughout its session,
message and device modules. Migrate older `isaacteleop` imports and the
dependency pin before switching packages. If upgrading from a 1.5 build,
use a clean build tree to avoid stale package metadata during stub generation.

```bash
source "$HOME/env_isaaclab/bin/activate"
cd "$HOME/IsaacCapture"
python -m pip uninstall -y isaacteleop
python -m pip install "isaaccapture[cloudxr]==1.9+local" --find-links ./install/wheels
python -m pip install -e ./examples/noitom
```

#### Live G1 teleoperation

Choose one mode before launching. Both use the same Noitom plugin and Pink IK.
The G1 base stays fixed and leg actions are disabled, so walking motions drive
upper-body gestures without moving the robot across the floor.

- **With SOMA** — follow the [SOMA-X setup](#soma-intermediate-pose) once,
  then use the command below. The task fits live joint measurements to a
  SOMA skeleton and computes pelvis-relative arm targets. See [waist control](#waist-control) for torso tracking.
- **Without SOMA** — replace the two lines under `# Live SOMA` with
  `unset SOMA_X_ROOT SOMA_MOTION`. Hold a neutral pose at startup and after
  each reset. The [direct pipeline](#behavior-without-soma) uses Noitom
  measurements and a calibrated reference pose. It requires no SOMA-X SDK
  or model assets.

Replace the documentation address `192.0.2.10` and example port `8001` with
your HDS TCP endpoint. By default Isaac Lab starts CloudXR. If you already
have a running service, uncomment the CloudXR environment line. Set `NOITOM_CLEAR_WORKSPACE=0` to keep the
packing table and object.

```bash
cd "$HOME/IsaacLab"
export VIRTUAL_ENV="$HOME/env_isaaclab"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$HOME/IsaacCapture/examples/noitom/python:$(printf '%s:' "$PWD"/source/*)"

# Live SOMA
unset SOMA_MOTION
export SOMA_X_ROOT="$HOME/SOMA-X"

# Replace with your HDS TCP host and port.
export NOITOM_HOST=192.0.2.10
export NOITOM_PORT=8001
export NOITOM_CLEAR_WORKSPACE=1
export NOITOM_WAIST_MODE=stable
# For an existing CloudXR runtime, uncomment the next line.
# source "$HOME/.cloudxr/run/cloudxr.env"

./isaaclab.sh -p scripts/environments/teleoperation/teleop_se3_agent.py \
  --task Isaac-PickPlace-Locomanipulation-G1-Noitom-Abs-v0 \
  --visualizer kit \
  --xr \
  --external_callback isaaccapture_examples.noitom.noitom_tasks.register_tasks
```

If Kit is waiting for an OpenXR session, select **Start AR** in the XR panel.
The Noitom plugin starts when Kit provides the session handles.
Check that the tracker and publisher log the same collection ID and that
the first avatar frame reports `valid_full_body_joints=24/24`. Raise one arm
and check the corresponding G1 arm in Kit.

For a desktop browser, open the [CloudXR simulation client](https://nvidia.github.io/IsaacCapture/client/v1.7.135/?immersiveMode=vr&codec=h264&perEyeWidth=1024&perEyeHeight=896#/sim),
enter the CloudXR host address and connect. The link selects VR, H.264 and
1024 × 896 pixels per eye. Select **Play mode**, hold **Left Shift + S** to
back away from G1, and move the mouse to aim. Press **Esc** to release the pointer.

#### Waist control

Set `NOITOM_WAIST_MODE` in the launch block before starting Isaac Lab.
The setting applies to live input with or without SOMA and to SOMA playback.

| Mode | Behavior |
| --- | --- |
| `stable` (default) | The first valid torso orientation after reset sets neutral. Small changes are ignored. Larger turns and bends are smoothed and rate-limited. |
| `locked` | Constrain the waist joints to their initial positions for arm-only tests. |
| `original` | Restore the original joint drives and let Pink solve the waist and arms together. |

In `stable` mode, waist pitch is limited to 28° forward and 15° backward.
Start upright in `stable` mode. Press **R** while upright to recenter.
With SOMA in `stable` mode, yaw follows the chest relative to the pelvis.
Pitch and roll follow chest tilt from world vertical, so bowing at the hips
still bends the waist. Turning the whole body upright leaves the waist centered.
Pitch tracking starts above 5° and stops at 4°. Smoothing and a 30°/s pitch
rate limit reduce jitter and sudden changes.

In `stable` and `locked`, Pink solves only the arms, so a distant wrist
target may be unreachable. The [waist controller](python/isaaccapture_examples/noitom/waist.py)
sets waist targets separately and overrides waist damping, armature and
simulation velocity limits. The other joint drives retain their task settings.

The tested Isaac Lab PickPlace task uses two different pitch limits.
Pink's `g1_29dof_with_hand_only_kinematics.urdf` specifies ±15° for
`waist_pitch_joint`. The simulated PhysX articulation allows ±0.52 rad
(about ±29.8°). The 28° forward target leaves about 1.8° of margin in
simulation. It does not change the URDF or establish a hardware limit.

#### Verify a bow

[Watch the synchronized BVH, SOMA and G1 comparison](assets/bow-comparison.mp4)
(12 seconds, 30 fps). The left panel shows the Noitom joint data used
to reconstruct BVH. The middle panel shows the fitted SOMA skeleton.
The right panel renders G1 from joint positions recorded during an
Isaac Lab simulation replay. The panels share the same motion timeline.

Start upright, wave one arm, then bow twice, holding each bow for about
two seconds. Small torso movements should leave the waist near neutral.
During a deep bow, compare the G1 pitch target with the measured joint angle.
The human panels show hip-to-chest inclination, which can exceed G1's range.
In the recorded replay the target peaked at 27.99° and the joint reached
28.23°. Small tracking errors can occur near the target.

#### Rebuilds and manual plugin launch

pip treats an installed `1.9+local` as already satisfied, so after a rebuild
replace it explicitly. `--no-deps` keeps pip from reinstalling Isaac Lab's
other packages:

```bash
source "$HOME/env_isaaclab/bin/activate"
python -m pip install "isaaccapture==1.9+local" \
  --find-links "$HOME/IsaacCapture/install/wheels" --force-reinstall --no-deps
```

Each G1 task launch uses a unique `noitom_mocap_<suffix>` collection for its
auto-launched plugin and tracker so the tracker cannot read a previous session’s
last pose. Manually launched plugins use the default `noitom_mocap` collection.

For manual control, start the plugin in a separate terminal with the
CloudXR environment and HDS variables set. In the Isaac Lab terminal,
set `export NOITOM_MOCAP_AUTO_LAUNCH=0` before running the live command.

```bash
"$HOME/IsaacCapture/install/plugins/noitom_mocap/noitom_mocap_plugin" \
  --protocol=tcp --host="$NOITOM_HOST" --port="$NOITOM_PORT"
```

### Behavior without SOMA

Use this block in place of the live SOMA settings in the
[launch command](#live-g1-teleoperation). A missing SDK or invalid asset
path does not trigger an automatic fallback while SOMA is selected.

```bash
unset SOMA_X_ROOT SOMA_MOTION
```

Retargeting lives in `noitom_retargeting.py` and is wired by
`noitom_tasks.py`. It maps the Noitom torso orientation and arm bones into G1
Pink IK frame targets. The robot root stays fixed. The selected [waist mode](#waist-control)
determines how the torso target drives yaw, roll and pitch. Elbow and shoulder position tasks remain optional.

Pipeline:

```text
FullBodyPose (`body.noitom` vendor)
  -> torso frame (pelvis, SPINE3, shoulders)
  -> relative torso orientation + posture-based arm targets
  -> Pink IK frame-task action [wrists, torso, optional elbows/shoulders, hands]
```

Calibration:

1. After teleop reset, retargeting clears its neutral reference.
2. Hold a stable upper-body pose; the next valid frame becomes the neutral
   reference.
3. Motion is applied relative to that neutral pose.

Default settings live in `NoitomG1Settings` and
`NoitomRetargetingSettings`. When Kit visualization is enabled, the incoming
Noitom pose is shown as a cyan stick figure anchored to the robot pelvis.

### SOMA intermediate pose

[NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X) provides the Python
`soma` package, body model and reference skeleton. Isaac Capture uses the
model to build the actor's skeleton, then fits Noitom measurements to it.
The G1 task converts the resulting pose into Pink IK targets. SOMA-X is
optional for live tracking and required for native SOMA clip playback.

Install Git LFS and run this once for a new checkout. The revision below
matches the tested SDK. `SOMA_X_ROOT` points to the repository root because
the task loads the rig and body model from `$SOMA_X_ROOT/assets`.

```bash
source "$HOME/env_isaaclab/bin/activate"
export SOMA_X_ROOT="$HOME/SOMA-X"
git clone https://github.com/NVlabs/SOMA-X.git "$SOMA_X_ROOT"
git -C "$SOMA_X_ROOT" checkout 01ab5b5c0876058bd27d34b1607d74b2e55e0cf4
git -C "$SOMA_X_ROOT" lfs pull
python -m pip install "$SOMA_X_ROOT"
```

With `SOMA_MOTION` unset, setting `SOMA_X_ROOT` selects live SOMA fitting.
It uses the mean SOMA identity unless `SOMA_IDENTITY` points to an actor identity NPZ
containing `identity_model_type` and `identity_coeffs`. The fitter aligns the
shaped skeleton's bones to measured joint directions and uses T-pose-relative
orientations for twist.
Finger joints follow the hand in their rest pose. A missing pelvis produces
an absent frame. G1 holds the last action when required upper-body joints
are unavailable.

For file playback, replace `unset SOMA_MOTION` in the live command with
`export SOMA_MOTION=/path/to/motion_actor_soma.npz`. Keep `SOMA_X_ROOT` set.
Playback skips the live Noitom plugin.
Use metric, T-pose-relative body clips in SOMA public joint order. The clip supplies the actor identity.
Playback follows simulation time, holds the final frame, and restarts on
reset. The `pose` output retains root motion. G1 tracks targets relative to
the pelvis, so turning or walking does not move the fixed base.

Pink tracks both wrists, with elbow and shoulder tasks enabled by default.
Only `original` includes the torso in the Pink solve. Each changed target
advances IK from the last joint command. Missing or repeated poses hold
that command while PickPlace physics continues to run. The task retains
its normal gravity, simulation rate and robot assets. See [waist control](#waist-control)
for the actuator overrides.
