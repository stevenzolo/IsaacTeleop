# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-lower-body Noitom G1 task configuration and action-layout tests."""

from __future__ import annotations

import json

import numpy as np

from isaaccapture_examples.noitom.noitom_retargeting import (
    DEFAULT_NOITOM_IK_CONFIG_PATH,
    ArmIkTargets,
    SE3Pose,
)
from isaaccapture_examples.noitom.noitom_tasks import (
    DEFAULT_NOITOM_G1_SETTINGS,
    G1LocomanipulationAction,
    NoitomLocomanipulationG1EnvCfg,
    _make_action,
    g1_action_dim,
)


def _pose(seed: float) -> SE3Pose:
    return SE3Pose(
        position=np.array([seed, seed + 1.0, seed + 2.0]),
        quaternion_xyzw=np.array([seed + 3.0, seed + 4.0, seed + 5.0, seed + 6.0]),
    )


def _targets() -> ArmIkTargets:
    return ArmIkTargets(
        left_wrist=_pose(0.0),
        right_wrist=_pose(10.0),
        torso=_pose(60.0),
        left_elbow=_pose(20.0),
        right_elbow=_pose(30.0),
        left_shoulder=_pose(40.0),
        right_shoulder=_pose(50.0),
    )


def test_fixed_lower_body_action_dimensions_share_one_source() -> None:
    assert g1_action_dim(use_arm_ik_frame_tasks=True) == 63
    assert g1_action_dim(use_arm_ik_frame_tasks=False) == 35
    assert G1LocomanipulationAction(use_arm_ik_frame_tasks=True).types[0].shape == (63,)
    assert G1LocomanipulationAction(use_arm_ik_frame_tasks=False).types[0].shape == (
        35,
    )


def test_arm_frame_action_is_49_pose_plus_14_hand_values() -> None:
    targets = _targets()
    action = _make_action(targets, use_arm_ik_frame_tasks=True)
    expected_poses = np.concatenate(
        [
            targets.left_wrist.as_action_pose(),
            targets.right_wrist.as_action_pose(),
            targets.torso.as_action_pose(),
            targets.left_elbow.as_action_pose(),
            targets.right_elbow.as_action_pose(),
            targets.left_shoulder.as_action_pose(),
            targets.right_shoulder.as_action_pose(),
        ]
    )

    assert action.shape == (63,)
    np.testing.assert_allclose(action[:49], expected_poses)
    np.testing.assert_allclose(action[49:63], 0.0)


def test_wrist_torso_action_is_21_pose_plus_14_hand_values() -> None:
    targets = _targets()
    action = _make_action(targets, use_arm_ik_frame_tasks=False)
    expected_poses = np.concatenate(
        [
            targets.left_wrist.as_action_pose(),
            targets.right_wrist.as_action_pose(),
            targets.torso.as_action_pose(),
        ]
    )

    assert action.shape == (35,)
    np.testing.assert_allclose(action[:21], expected_poses)
    np.testing.assert_allclose(action[21:35], 0.0)


def _select_direct_pink(monkeypatch):
    # A live SOMA shell selects its own frame weights even in original waist mode.
    monkeypatch.delenv("SOMA_X_ROOT", raising=False)
    monkeypatch.delenv("SOMA_MOTION", raising=False)
    monkeypatch.setenv("NOITOM_WAIST_MODE", "original")


def test_noitom_env_disables_agile_policy_and_preserves_pink_scope(
    capsys, monkeypatch
) -> None:
    _select_direct_pink(monkeypatch)
    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "0")
    cfg = NoitomLocomanipulationG1EnvCfg()

    spawn = cfg.scene.robot.spawn
    assert (
        spawn.articulation_props
        if hasattr(spawn.articulation_props, "fix_root_link")
        else spawn
    ).fix_root_link is True
    assert cfg.actions.lower_body_joint_pos is None
    assert cfg.observations.lower_body_policy is None
    assert "root_fixed=1 leg_action=disabled action_dim=63" in capsys.readouterr().out

    pink_action = cfg.actions.upper_body_ik
    controlled_patterns = pink_action.pink_controlled_joint_names
    assert "waist_.*_joint" in controlled_patterns
    assert not any(
        leg_name in pattern
        for pattern in controlled_patterns
        for leg_name in ("hip", "knee", "ankle")
    )
    pink_tasks = pink_action.controller.variable_input_tasks
    assert len(pink_tasks) == 8
    assert [(task.position_cost, task.orientation_cost) for task in pink_tasks[:7]] == [
        (5.0, 0.75),
        (5.0, 0.75),
        (0.0, 5.0),
        (0.5, 0.0),
        (0.5, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ]
    assert pink_tasks[2].frame == "torso_link"
    assert pink_tasks[7].cost == 0.05
    assert pink_action.controller.fail_on_joint_limit_violation is False
    assert DEFAULT_NOITOM_G1_SETTINGS.use_arm_ik_frame_tasks is True
    assert DEFAULT_NOITOM_G1_SETTINGS.wrist_pitch_limit_deg == 80.0
    assert DEFAULT_NOITOM_G1_SETTINGS.wrist_yaw_limit_deg == 80.0
    assert not any(
        "agile" in str(value).lower()
        for value in vars(cfg.actions).values()
        if value is not None
    )


def test_noitom_env_loads_every_pink_weight_from_json(tmp_path, monkeypatch) -> None:
    _select_direct_pink(monkeypatch)
    raw = json.loads(DEFAULT_NOITOM_IK_CONFIG_PATH.read_text(encoding="utf-8"))
    expected_arm_weights = {
        "left_wrist_yaw_link": (1.0, 1.1),
        "right_wrist_yaw_link": (2.0, 2.1),
        "left_elbow_link": (3.0, 3.1),
        "right_elbow_link": (4.0, 4.1),
        "left_shoulder_yaw_link": (5.0, 5.1),
        "right_shoulder_yaw_link": (6.0, 6.1),
    }
    for link, (position_weight, rotation_weight) in expected_arm_weights.items():
        raw["ik_match_table"][link][1:3] = [position_weight, rotation_weight]
    raw["pink_task_weights"] = {
        "torso_position": 7.0,
        "torso_rotation": 7.1,
        "null_space_posture": 8.0,
    }
    config_path = tmp_path / "custom-pink-weights.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setenv("NOITOM_IK_CONFIG", str(config_path))
    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "0")

    pink_tasks = NoitomLocomanipulationG1EnvCfg().actions.upper_body_ik.controller.variable_input_tasks

    assert [(task.position_cost, task.orientation_cost) for task in pink_tasks[:7]] == [
        (1.0, 1.1),
        (2.0, 2.1),
        (7.0, 7.1),
        (3.0, 3.1),
        (4.0, 4.1),
        (5.0, 5.1),
        (6.0, 6.1),
    ]
    assert pink_tasks[7].cost == 8.0


def test_soma_uses_pelvis_relative_pose_tasks(monkeypatch, tmp_path):
    monkeypatch.setenv("NOITOM_WAIST_MODE", "original")
    from isaaccapture_examples.noitom import noitom_tasks

    monkeypatch.setattr(noitom_tasks, "_plugin_search_paths", lambda: [tmp_path])
    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "1")
    monkeypatch.setenv("SOMA_X_ROOT", "/unused")
    monkeypatch.delenv("SOMA_MOTION", raising=False)
    monkeypatch.setenv("NOITOM_HOST", "192.0.2.1")
    monkeypatch.setenv("NOITOM_PORT", "8001")
    cfg = NoitomLocomanipulationG1EnvCfg()
    monkeypatch.setattr(
        noitom_tasks,
        "build_noitom_g1_locomanipulation_pipeline",
        lambda settings: settings.collection_id,
    )
    collection = cfg.isaac_teleop.pipeline_builder()
    assert collection.startswith("noitom_mocap_")
    assert (
        NoitomLocomanipulationG1EnvCfg().isaac_teleop.pipeline_builder() != collection
    )
    assert cfg.isaac_teleop.plugins[0].plugin_args == [
        f"--collection-id={collection}",
        "--protocol=tcp",
        "--host=192.0.2.1",
        "--port=8001",
    ]
    *frames, posture = cfg.actions.upper_body_ik.controller.variable_input_tasks
    assert [task.position_cost for task in frames] == [10, 10, 0.7, 1, 1, 1.5, 1.5]
    assert [task.orientation_cost for task in frames] == [1.5, 1.5, 4, 2, 2, 2, 2]
    assert frames[2].frame == "torso_link"
    assert all(task.base_link_frame_name.endswith("_pelvis") for task in frames)
    assert (posture.cost, posture.gain, posture.lm_damping) == (0.05, 0.25, 50)


def test_manual_noitom_plugin_keeps_default_collection(monkeypatch):
    from isaaccapture_examples.noitom import noitom_tasks

    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "0")
    settings = noitom_tasks._noitom_settings_from_env()
    assert settings.collection_id == "noitom_mocap"
    assert noitom_tasks._noitom_plugin_configs(settings) == []


def test_soma_pause_and_reset_are_per_environment(monkeypatch):
    monkeypatch.setenv("NOITOM_WAIST_MODE", "original")
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch

    monkeypatch.setenv("SOMA_X_ROOT", "/unused")
    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "0")
    cfg = NoitomLocomanipulationG1EnvCfg().actions.upper_body_ik
    term = cfg.class_type.__new__(cfg.class_type)
    term.cfg = cfg
    term._env = SimpleNamespace(step_dt=0.02, device="cpu")
    term._num_frame_tasks = 7
    term._isaaclab_controlled_joint_ids = [0]
    term._raw_actions = torch.zeros(2, 63)
    term._reference = torch.zeros(2, 1)
    term._lower, term._upper = term._reference - 1, term._reference + 1
    term._asset = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=SimpleNamespace(torch=term._reference.clone())
        )
    )
    term._ik_controllers = [Mock(), Mock()]
    for controller in term._ik_controllers:
        controller.cfg.variable_input_tasks = [
            task.class_type(task) for task in cfg.controller.variable_input_tasks
        ]
        controller.compute.return_value = torch.tensor([0.5])
    action = torch.zeros_like(term._raw_actions)
    action[:, 6:49:7] = 1
    term.process_actions(action)
    term.process_actions(action.clone())
    for controller in term._ik_controllers:
        controller.compute.assert_called_once()
    assert torch.all(term._compute_ik_solutions() == 0.5)
    action[0, 0] = 0.1
    term.process_actions(action)
    assert term._ik_controllers[0].compute.call_count == 2
    term._ik_controllers[1].compute.assert_called_once()
    term.reset([0])
    assert term._compute_ik_solutions().tolist() == [[0.0], [0.5]]


def test_waist_deadband_hysteresis_rate_and_reset():
    from scipy.spatial.transform import Rotation
    from isaaccapture_examples.noitom.waist import WaistFilter

    neutral = Rotation.from_euler("ZXY", [55, -6, 4], degrees=True)
    waist = WaistFilter(0.02)

    def sample(*angles):
        torso = neutral * Rotation.from_euler("ZXY", angles, degrees=True)
        return np.rad2deg(waist.update(torso.as_quat()))

    np.testing.assert_allclose(sample(0, 0, 0), 0)
    np.testing.assert_allclose(sample(4.5, 3.5, -4.5), 0)
    np.testing.assert_allclose(sample(80, 40, -40), [1.2, 0.4, -0.6])
    sample(4.5, 3.5, -4.5)
    assert waist.active.all()
    sample(3, 2, -3)
    assert not waist.active.any()
    for _ in range(200):
        final = sample(80, 40, -40)
    np.testing.assert_allclose(final, [35, 10, -15], atol=1e-5)
    waist.reset()
    np.testing.assert_allclose(sample(30, 20, -5), 0)


def test_waist_modes_are_task_local(monkeypatch):
    import pytest

    monkeypatch.setenv("NOITOM_MOCAP_AUTO_LAUNCH", "0")
    monkeypatch.delenv("NOITOM_WAIST_MODE", raising=False)
    for mode in ("stable", "locked", "original"):
        if mode != "stable":
            monkeypatch.setenv("NOITOM_WAIST_MODE", mode)
        cfg = NoitomLocomanipulationG1EnvCfg()
        ik = cfg.actions.upper_body_ik
        waist = cfg.scene.robot.actuators["waist"]
        assert ("waist_.*_joint" in ik.pink_controlled_joint_names) == (
            mode == "original"
        )
        if mode == "original":
            assert waist.damping["waist_roll_joint"] == 5
        else:
            assert waist.velocity_limit_sim["waist_roll_joint"] == np.deg2rad(20)
            assert ik.controller.variable_input_tasks[2].orientation_cost == 0
    monkeypatch.setenv("NOITOM_WAIST_MODE", "invalid")
    with pytest.raises(ValueError, match="NOITOM_WAIST_MODE"):
        NoitomLocomanipulationG1EnvCfg()


def test_waist_tracks_torso_only_and_holds_stale_samples():
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from isaaccapture_examples.noitom.waist import _waist_action

    class FakeArmAction:
        def __init__(self, cfg, env):
            self._asset = env.robot
            self._raw_actions = torch.zeros(2, 35)
            self._reference = torch.zeros(2, 3)
            self._num_frame_tasks = 3

        def process_actions(self, actions):
            self._raw_actions.copy_(actions)

        def reset(self, env_ids):
            self._raw_actions[env_ids] = 0

        def apply_actions(self):
            pass

    robot = Mock()
    robot.data.joint_names = [
        "waist_pitch_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
    ]
    robot.data.default_joint_pos.torch = torch.zeros(2, 3)
    env = SimpleNamespace(robot=robot, num_envs=2, step_dt=0.02)
    term = _waist_action(FakeArmAction, "stable", True)(None, env)
    a = torch.zeros(2, 35)
    a[:, 6:21:7] = 1
    term.process_actions(a)
    a[:, 0] = 0.4
    term.process_actions(a)
    assert not term._reference.any()
    a[:, 19:21] = torch.tensor([0.5, 0.8660254])
    term.process_actions(a)
    before = term._reference.clone()
    assert (before[:, 1] > 0).all() and not before[:, [0, 2]].any()
    term.process_actions(a)
    term.process_actions(torch.zeros_like(a))
    torch.testing.assert_close(term._reference, before)
    term.reset([0])
    term.process_actions(a)
    assert not term._reference[0].any()
    assert term._reference[1, 1] > before[1, 1]
    term.apply_actions()
    assert robot.set_joint_position_target_index.call_args.kwargs["joint_ids"] == [
        1,
        2,
        0,
    ]
