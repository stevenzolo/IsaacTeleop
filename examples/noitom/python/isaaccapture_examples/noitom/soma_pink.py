# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map SOMA to pelvis-relative G1 frame tasks for Isaac Lab Pink."""

import numpy as np
from scipy.spatial.transform import Rotation

from isaaccapture.retargeters.soma.nodes import soma_port
from isaaccapture.retargeting_engine.interface import BaseRetargeter

# SOMA-X bind frames composed with NVIDIA soma-retargeter's Unitree G1
# scaler offsets (xyzw). The right arm has a different local basis.
SOMA_JOINTS = (
    "Hips",
    "Chest",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
)
_BIND = Rotation.from_quat(
    [
        [-0.50261, -0.50261, -0.49738, 0.49738],
        [-0.49998, -0.49998, -0.50002, 0.50002],
        [-0.08054, -0.68856, -0.03705, 0.71974],
        [-0.08387, -0.00361, 0.02864, 0.99606],
        [-0.06549, 0.01824, -0.05003, -0.99643],
        [0.68856, 0.08054, 0.71974, -0.03705],
        [0.00361, 0.08387, 0.99606, 0.02864],
        [0.01824, -0.06549, 0.99643, 0.05003],
    ]
)
_OFFSETS = np.array(
    [
        [0, 0, 0],
        [0.0025, 0, -0.1096],
        [0.0102, 0.0123, -0.0383],
        [0.0148, -0.0187, 0.0016],
        [0, 0, 0],
        [0.0102, -0.0123, -0.0383],
        [0.0148, 0.0187, 0.0016],
        [0, 0, 0],
    ]
)


def pelvis_targets(positions, rotations, *, stable=False):
    """Map SOMA T-pose world transforms into G1 pelvis coordinates."""
    world = Rotation.from_matrix(rotations) * _BIND
    inverse = world[0].inv()
    xyz = 0.78514868 * (positions - positions[0]) + world.apply(_OFFSETS)
    relative = inverse * world[1:]
    quats = relative.as_quat()
    if stable:
        # Pelvis inversion cancels a hip hinge. Recover chest tilt from SOMA
        # world up expressed in chest axes, independent of global heading.
        x, y, z = world[1].inv().apply([0, 1, 0])
        yaw = relative[0].as_euler("ZXY")[0]
        roll = np.arctan2(y, np.hypot(x, z))
        pitch = np.arctan2(-x, z)
        quats[0] = Rotation.from_euler("ZXY", [yaw, roll, pitch]).as_quat()
    return np.column_stack((inverse.apply(xyz[1:]), quats))


# Keep action slots and Pink tasks in the same order. Indices refer to SOMA_JOINTS.
_FRAMES = (
    (4, "left_wrist_yaw_link", 10.0, 1.5),
    (7, "right_wrist_yaw_link", 10.0, 1.5),
    (1, "torso_link", 0.7, 4.0),
    (3, "left_elbow_link", 1.0, 2.0),
    (6, "right_elbow_link", 1.0, 2.0),
    (2, "left_shoulder_roll_link", 1.5, 2.0),
    (5, "right_shoulder_roll_link", 1.5, 2.0),
)


def _frames(use_arm_frames):
    return _FRAMES if use_arm_frames else _FRAMES[:3]


class SomaPinkTargets(BaseRetargeter):
    def __init__(self, action_type, use_arm_frames, enable_motion, *, stable=False):
        self.stable = stable
        self.action_type = action_type
        self.enable_motion = enable_motion
        self.rows = [index - 1 for index, *_ in _frames(use_arm_frames)]
        self.held = np.zeros(action_type.types[0].shape, dtype=np.float32)
        super().__init__("soma_to_g1")

    def input_spec(self):
        return {"soma": soma_port()}

    def output_spec(self):
        return {"action": self.action_type}

    def _compute_fn(self, inputs, outputs, context):
        if context.execution_events.reset:
            self.held.fill(0)
        if self.enable_motion and not inputs["soma"].is_none:
            frame = inputs["soma"][0]
            ids = [frame.skeleton.names.index(name) for name in SOMA_JOINTS]
            if frame.observed[ids].all():
                p, r = frame.forward_kinematics()
                targets = pelvis_targets(p[ids], r[ids], stable=self.stable)
                self.held[: 7 * len(self.rows)] = targets[self.rows].ravel()
        outputs["action"][0] = self.held.copy()


def pink_tasks(prefix, use_arm_frames):
    from isaaclab.controllers.pink_ik import LocalFrameTaskCfg, NullSpacePostureTaskCfg
    from isaaclab.controllers.pink_ik.pink_tasks import LocalFrameTask
    from isaaclab.controllers.pink_ik.null_space_posture_task import (
        NullSpacePostureTask,
    )

    frames = [
        LocalFrameTaskCfg(
            class_type=LocalFrameTask,
            base_link_frame_name=prefix + "pelvis",
            frame=link if link == "torso_link" else prefix + link,
            position_cost=position,
            orientation_cost=orientation,
            gain=0.8,
            lm_damping=0.01,
        )
        for _, link, position, orientation in _frames(use_arm_frames)
    ]
    posture = NullSpacePostureTaskCfg(
        class_type=NullSpacePostureTask,
        cost=0.05,
        gain=0.25,
        lm_damping=50.0,
        controlled_frames=[t.frame for t in frames[:2]],
        controlled_joints=[
            f"{part}_{axis}_joint"
            for part in ("left_shoulder", "right_shoulder", "waist")
            for axis in ("pitch", "roll", "yaw")
        ],
    )
    return [*frames, posture]


def soma_action_class(waist_margin):
    import pinocchio as pin
    from isaaclab.envs.mdp.actions.pink_task_space_actions import (
        PinkInverseKinematicsAction,
    )

    class SomaPinkAction(PinkInverseKinematicsAction):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._reference = self._asset.data.default_joint_pos.torch.clone()
            ids = self._isaaclab_controlled_joint_ids
            # Inherit the simulation device and dtype without importing Torch in the mapper.
            margin = self._reference.new_tensor(
                [
                    waist_margin if name.startswith("waist_") else 0.0
                    for name in self._isaaclab_controlled_joint_names
                ]
            )
            limits = self._asset.data.joint_pos_limits.torch[:, ids]
            self._lower = limits[..., 0] + margin
            self._upper = limits[..., 1] - margin
            self._target_hand_joint_positions = self._raw_actions[
                :, -self.hand_joint_dim :
            ]

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            self._reference[ids] = self._asset.data.default_joint_pos.torch[ids]

        def process_actions(self, actions):
            # The PickPlace URDF has a fixed offset between its root and pelvis.
            # LocalFrameTask takes these pelvis targets directly.
            poses = actions[:, : self._num_frame_tasks * 7]
            changed = (poses != self._raw_actions[:, : poses.shape[1]]).any(dim=1)
            self._raw_actions.copy_(actions)
            for i in changed.nonzero().flatten().tolist():
                targets = poses[i].cpu().numpy().astype(float).reshape(-1, 7)
                if not np.isfinite(targets).all() or not np.all(
                    np.linalg.norm(targets[:, 3:], axis=1) > 0
                ):
                    continue
                controller = self._ik_controllers[i]
                tasks = controller.cfg.variable_input_tasks[: self._num_frame_tasks]
                for task, pose in zip(tasks, targets, strict=True):
                    task.set_target(pin.XYZQUATToSE3(pose))
                q = controller.compute(
                    self._reference[i].cpu().numpy(), self._env.step_dt
                )
                self._reference[i, self._isaaclab_controlled_joint_ids] = q.clamp(
                    self._lower[i], self._upper[i]
                )

        def _compute_ik_solutions(self):
            # Physics substeps and stale HDS packets must not integrate IK again.
            return self._reference[:, self._isaaclab_controlled_joint_ids]

    return SomaPinkAction
