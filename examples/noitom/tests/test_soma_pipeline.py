# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the live and native-file paths on the same turning and reaching motion."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from isaaccapture_examples.noitom.soma_pink import SomaPinkTargets
from isaaccapture.retargeters.soma import SomaFrame, SomaSkeleton
from isaaccapture.retargeters.soma.nodes import FullBodyToSoma, SomaPlayback
from isaaccapture.retargeting_engine.interface import (
    ComputeContext,
    GraphTime,
    OptionalTensorGroup,
    OutputCombiner,
)
from isaaccapture.retargeting_engine.tensor_types import (
    FullBodyInputIndex,
)
from isaaccapture_examples.noitom.noitom_tasks import G1LocomanipulationAction


def _action(source):
    node = SomaPinkTargets(G1LocomanipulationAction(), True, True)
    return node.connect({"soma": source.output("soma")}).output("action")


def _body_skeleton():
    names = (
        "Hips",
        "LeftLeg",
        "RightLeg",
        "Spine1",
        "LeftShin",
        "RightShin",
        "Spine2",
        "LeftFoot",
        "RightFoot",
        "Chest",
        "Neck1",
        "LeftShoulder",
        "RightShoulder",
        "Head",
        "LeftArm",
        "RightArm",
        "LeftForeArm",
        "RightForeArm",
        "LeftHand",
        "RightHand",
    )
    parents = np.array(
        [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 9, 9, 9, 10, 11, 12, 14, 15, 16, 17]
    )
    positions = np.array(
        [
            (0, 0, 0),
            (0.1, 0, 0),
            (-0.1, 0, 0),
            (0, 0.1, 0),
            (0.1, -0.4, 0),
            (-0.1, -0.4, 0),
            (0, 0.2, 0),
            (0.1, -0.8, 0),
            (-0.1, -0.8, 0),
            (0, 0.3, 0),
            (0, 0.4, 0),
            (0.1, 0.3, 0),
            (-0.1, 0.3, 0),
            (0, 0.5, 0),
            (0.2, 0.3, 0),
            (-0.2, 0.3, 0),
            (0.5, 0.3, 0),
            (-0.5, 0.3, 0),
            (0.8, 0.3, 0),
            (-0.8, 0.3, 0),
        ]
    )
    return SomaSkeleton(names, parents, positions)


def test_live_and_playback_drive_same_g1():
    rig = _body_skeleton()
    names = rig.names
    live = FullBodyToSoma(rig)
    rotations = np.tile(np.eye(3), (2, len(names), 1, 1))
    rotations[1, 0] = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    rotations[1, 14] = Rotation.from_euler("z", 25, degrees=True).as_matrix()
    frames = [
        SomaFrame(rig, i * 100000000, np.array([i, 1, 0]), r, np.ones(len(names), bool))
        for i, r in enumerate(rotations)
    ]
    playback = SomaPlayback(
        SimpleNamespace(frame=frames.__getitem__, fps=10, poses=rotations)
    )

    def connect(source):
        return OutputCombiner(
            {
                "action": _action(source),
                "pose": source.output("soma"),
            }
        )

    from_live, from_file = connect(live), connect(playback)
    for frame in frames:
        p, r = frame.forward_kinematics()
        ctx = ComputeContext(
            graph_time=GraphTime(frame.timestamp_ns, frame.timestamp_ns)
        )
        group = OptionalTensorGroup(live.input_spec()["body"])
        xyz, quats, valid = (
            np.zeros((24, 3), np.float32),
            np.zeros((24, 4), np.float32),
            np.zeros(24, np.uint8),
        )
        for src, dst in live.fitter.indices:
            xyz[src], quats[src], valid[src] = (
                p[dst],
                Rotation.from_matrix(r[dst]).as_quat(),
                1,
            )
        group[FullBodyInputIndex.JOINT_POSITIONS] = xyz
        group[FullBodyInputIndex.JOINT_ORIENTATIONS] = quats
        group[FullBodyInputIndex.JOINT_VALID] = valid
        result = from_file.execute_pipeline({}, ctx)
        expected = result["action"][0]
        assert expected.shape == (63,)
        np.testing.assert_array_equal(expected[49:], 0)
        np.testing.assert_allclose(
            result["pose"][0].local_rotations, frame.local_rotations
        )
        actual = from_live.execute_pipeline({live.name: {"body": group}}, ctx)[
            "action"
        ][0]
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        group.set_none()
        np.testing.assert_array_equal(
            from_live.execute_pipeline({live.name: {"body": group}}, ctx)["action"][0],
            actual,
        )


def test_unobserved_joints_hold_local_pose_under_moving_parent():
    body = _body_skeleton()
    wrist = body.names.index("LeftHand")
    rig = SomaSkeleton(
        (*body.names, "LeftHandIndex1"),
        np.append(body.parents, wrist),
        np.vstack((body.rest_positions, body.rest_positions[wrist] + [0.04, 0, 0])),
    )
    fit = FullBodyToSoma(rig).fitter
    xyz = np.zeros((24, 3))
    for src, dst in fit.indices:
        xyz[src] = rig.rest_positions[dst]
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (24, 1))
    valid = np.ones(24, dtype=bool)
    fit.fit(xyz, quat, valid, 0)
    quat[20] = Rotation.from_rotvec([0.4, -0.2, 0.3]).as_quat()
    held = fit.fit(xyz, quat, valid, 1).local_rotations[wrist].copy()
    assert not np.allclose(held, np.eye(3))
    valid[20] = False
    for step in range(2, 64):
        quat[18] = Rotation.from_rotvec([step * 0.03, 0.2, -0.1]).as_quat()
        frame = fit.fit(xyz, quat, valid, step)
        np.testing.assert_array_equal(frame.local_rotations[wrist], held)
        np.testing.assert_array_equal(frame.local_rotations[-1], np.eye(3))
        _, world = frame.forward_kinematics()
        np.testing.assert_allclose(
            world[-1], world[rig.parents[wrist]] @ held, atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.det(world), 1.0, atol=1e-12, rtol=0)


def test_t_pose_axes_preserve_both_wrist_rotations_at_start_and_reset():
    rig = _body_skeleton()
    fit = FullBodyToSoma(rig, t_pose_axes=True).fitter
    xyz = np.zeros((24, 3))
    for src, dst in fit.indices:
        xyz[src] = rig.rest_positions[dst]
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (24, 1))
    wrists = [rig.names.index(name) for name in ("LeftHand", "RightHand")]
    valid = np.ones(24, dtype=bool)
    for angle in (70, -45):
        fit.reset()
        rotations = Rotation.from_euler(
            "xy", [[angle, 30], [-angle, -30]], degrees=True
        )
        quat[[20, 21]] = rotations.as_quat()
        frame = fit.fit(xyz, quat, valid, 0)
        _, world = frame.forward_kinematics()
        np.testing.assert_allclose(world[wrists], rotations.as_matrix(), atol=1e-12)


def test_fixed_base_turn_preserves_soma_and_only_raised_arm_moves():
    rig = _body_skeleton()
    rotations = np.tile(np.eye(3), (3, len(rig.names), 1, 1))
    rotations[1:, 0] = Rotation.from_euler("y", 135, degrees=True).as_matrix()
    rotations[2, rig.names.index("LeftArm")] = Rotation.from_euler(
        "z", 45, degrees=True
    ).as_matrix()
    frames = [
        SomaFrame(
            rig, i * 100000000, np.array([i, 1, 0]), r, np.ones(len(rig.names), bool)
        )
        for i, r in enumerate(rotations)
    ]
    playback = SomaPlayback(
        SimpleNamespace(frame=frames.__getitem__, fps=10, poses=rotations)
    )
    graph = OutputCombiner(
        {
            "action": _action(playback),
            "pose": playback.output("soma"),
        }
    )
    actions = []
    for frame in frames:
        ctx = ComputeContext(
            graph_time=GraphTime(frame.timestamp_ns, frame.timestamp_ns)
        )
        result = graph.execute_pipeline({}, ctx)
        np.testing.assert_allclose(
            result["pose"][0].local_rotations, frame.local_rotations
        )
        actions.append(result["action"][0].copy())
    np.testing.assert_allclose(actions[1], actions[0], atol=1e-6)
    assert actions[2][2] > actions[1][2] + 0.25
    np.testing.assert_allclose(actions[2][7:14], actions[1][7:14], atol=1e-6)


def test_wrist_twist_reaches_the_action_without_moving_the_hand():
    rig = _body_skeleton()
    rotations = np.tile(np.eye(3), (2, len(rig.names), 1, 1))
    rotations[1, rig.names.index("LeftHand")] = Rotation.from_euler(
        "x", 60, degrees=True
    ).as_matrix()
    frames = [
        SomaFrame(rig, i * 100000000, np.zeros(3), r, np.ones(len(rig.names), bool))
        for i, r in enumerate(rotations)
    ]
    source = SomaPlayback(
        SimpleNamespace(frame=frames.__getitem__, fps=10, poses=rotations)
    )
    graph = OutputCombiner({"action": _action(source)})
    before, after = [
        graph.execute_pipeline(
            {}, ComputeContext(graph_time=GraphTime(f.timestamp_ns, f.timestamp_ns))
        )["action"][0].copy()
        for f in frames
    ]
    np.testing.assert_allclose(after[:3], before[:3])
    np.testing.assert_allclose(after[7:], before[7:])
    delta = Rotation.from_quat(before[3:7]).inv() * Rotation.from_quat(after[3:7])
    np.testing.assert_allclose(delta.magnitude(), np.pi / 3, atol=1e-6)


def test_stable_waist_tracks_hip_hinge_and_side_bend_without_global_yaw():
    from isaaccapture_examples.noitom.soma_pink import _BIND, pelvis_targets
    from isaaccapture_examples.noitom.waist import WaistFilter

    def sample(heading, twist, roll, pitch, stable=True):
        pelvis = (
            Rotation.from_euler("y", heading, degrees=True)
            * Rotation.from_euler("x", -90, degrees=True)
            * Rotation.from_euler("ZXY", [0, roll, pitch], degrees=True)
        )
        chest = pelvis * Rotation.from_euler("z", twist, degrees=True)
        world = Rotation.concatenate([pelvis, chest] + [chest] * 6)
        rotations = (world * _BIND.inv()).as_matrix()
        return pelvis_targets(np.zeros((8, 3)), rotations, stable=stable)

    waist = WaistFilter(0.02, independent_axes=True)
    waist.update(sample(0, 0, 0, 0)[0, 3:])
    for angles, expected in [
        ((120, 0, 0, 0), [0, 0, 0]),
        ((120, 0, 0, 30), [0, 0, 18.2]),
        ((120, 0, 0, 60), [0, 0, 28]),
        ((120, 0, 0, -45), [0, 0, -15]),
        ((-80, 0, -15, 0), [0, -6, 0]),
        ((90, 20, 0, 0), [14.4, 0, 0]),
    ]:
        targets = sample(*angles)
        original = sample(*angles, stable=False)
        np.testing.assert_allclose(targets[1:], original[1:])
        for _ in range(200):
            result = waist.update(targets[0, 3:])
        np.testing.assert_allclose(np.rad2deg(result), expected, atol=1e-5)
