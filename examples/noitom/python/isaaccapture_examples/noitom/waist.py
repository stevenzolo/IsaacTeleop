# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent G1 waist targets for the Noitom upper-body task."""

import numpy as np
from scipy.spatial.transform import Rotation

# G1 torso chain relative to the pelvis, in URDF order.
_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
_ENTER = np.deg2rad([5, 4, 5])
_EXIT = _ENTER - np.deg2rad(1)
_GAIN = np.array([0.9, 0.5, 0.7])
_LOWER = np.deg2rad([-35, -10, -15])
_UPPER = np.deg2rad([35, 10, 28])
_RATE = np.deg2rad([60, 20, 30])
_TAU = np.array([0.12, 0.20, 0.18])


class WaistFilter:
    def __init__(self, dt, *, independent_axes=False):
        self.independent_axes = independent_axes
        self.alpha = -np.expm1(-dt / _TAU)
        self.max_step = dt * _RATE
        self.reset()

    def reset(self):
        self.neutral = None
        self.active = np.zeros(3, dtype=bool)
        self.target = np.zeros(3)

    def update(self, quat_xyzw):
        torso = Rotation.from_quat(quat_xyzw)
        if self.neutral is None:
            self.neutral = torso
        if self.independent_axes:
            # Relative yaw and gravity-based tilt have different reference frames.
            delta = torso.as_euler("ZXY") - self.neutral.as_euler("ZXY")
            angles = np.arctan2(np.sin(delta), np.cos(delta))
        else:
            angles = (self.neutral.inv() * torso).as_euler("ZXY")
        self.active = np.abs(angles) > np.where(self.active, _EXIT, _ENTER)
        delta = np.where(self.active, angles - np.sign(angles) * _EXIT, 0)
        desired = np.clip(delta * _GAIN, _LOWER, _UPPER)
        self.target += np.clip(
            (desired - self.target) * self.alpha, -self.max_step, self.max_step
        )
        return self.target


def configure_waist(cfg, mode, soma):
    if mode == "original":
        return
    if mode not in ("stable", "locked"):
        raise ValueError("NOITOM_WAIST_MODE must be stable, locked or original")

    ik = cfg.actions.upper_body_ik
    ik.pink_controlled_joint_names = [
        name for name in ik.pink_controlled_joint_names if not name.startswith("waist_")
    ]
    # Preserve the torso action slot while removing its residual from the arm solve.
    torso = ik.controller.variable_input_tasks[2]
    torso.position_cost = torso.orientation_cost = 0.0
    actuator = cfg.scene.robot.actuators["waist"]
    # Use dict.fromkeys only for scalar gains shared by all waist axes.
    actuator.damping = dict.fromkeys(_JOINTS, 160.0)
    actuator.armature = 0.15
    # Implicit actuators only enforce velocity_limit_sim in PhysX.
    actuator.velocity_limit = None
    actuator.velocity_limit_sim = dict(zip(_JOINTS, _RATE.tolist(), strict=True))
    ik.class_type = _waist_action(ik.class_type, mode, soma)


def _waist_action(base, mode, soma):
    class WaistAction(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            data = self._asset.data
            self._waist_ids = [data.joint_names.index(name) for name in _JOINTS]
            self._waist = data.default_joint_pos.torch[:, self._waist_ids].clone()
            if mode == "locked":
                limits = self._waist.unsqueeze(-1).repeat(1, 1, 2)
                self._asset.write_joint_position_limit_to_sim_index(
                    limits=limits, joint_ids=self._waist_ids
                )
            self._filters = [
                WaistFilter(env.step_dt, independent_axes=soma)
                for _ in range(env.num_envs)
            ]

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = range(len(self._filters))
            if isinstance(env_ids, slice):
                ids = ids[env_ids]
            elif env_ids is not None:
                ids = env_ids
            for i in ids:
                self._filters[i].reset()
                self._waist[i] = self._asset.data.default_joint_pos.torch[
                    i, self._waist_ids
                ]

        def process_actions(self, actions):
            if mode == "stable":
                poses = actions[:, : self._num_frame_tasks * 7]
                changed = (poses != self._raw_actions[:, : poses.shape[1]]).any(dim=1)
                for i in changed.nonzero().flatten().tolist():
                    targets = poses[i].cpu().numpy().reshape(-1, 7)
                    if np.isfinite(targets).all() and np.all(
                        np.linalg.norm(targets[:, 3:], axis=1) > 0
                    ):
                        self._waist[i] = self._waist.new_tensor(
                            self._filters[i].update(targets[2, 3:])
                        )
            if soma:
                # SOMA solves from the previous command, not the measured articulation.
                self._reference[:, self._waist_ids] = self._waist
            super().process_actions(actions)

        def apply_actions(self):
            super().apply_actions()
            self._asset.set_joint_position_target_index(
                target=self._waist, joint_ids=self._waist_ids
            )

    return WaistAction
