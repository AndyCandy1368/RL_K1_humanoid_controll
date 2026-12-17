import os
import math
import torch
import numpy as np

from pathlib import Path
from dataclasses import asdict

import mjlab.tasks
import source.tasks

from k1_course import CourseCfg
from k1_course.policy import load_checkpoint_policy

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import (
    quat_mul,
    quat_inv,
    matrix_from_quat,
)

from source.tasks.mimic import mdp

torch.backends.cudnn.enabled = False

ROOT = Path.home() / "kw_rl_termprj_2026"
V9 = ROOT / "mission/k1_motion_prior_hurdle_v9"

TASK = "Cyclo-Mimic-K1-Rev1-Dance1"

WALK_CKPT = (
    ROOT / "third_party/cyclo_mjlab_locomotion"
    / "logs/rsl_rl/k1_velocity_stairs"
    / "2026-12-04_01-35-06_stairs_resume_1024"
    / "model_9998.pt"
)

JUMP_CKPT = (
    ROOT / "third_party/cyclo_mjlab"
    / "logs/rsl_rl/k1_motion_prior_hurdle_v9b"
    / "2026-12-14_16-55-43"
    / "model_9999.pt"
)

MOTION = V9 / "motions/hurdle_v9b_short.npz"

SHIFT = float(os.getenv("JUMP_SHIFT", "0.0"))


class HybridPolicy:

    def __init__(self, env, device):

        self.env = env
        self.u = env.unwrapped
        self.device = device
        self.robot = self.u.scene["robot"]
        self.course = CourseCfg()

        assert self.u.num_envs == 1
        assert abs(self.u.step_dt - 0.02) < 1e-6

        # Existing walking policy
        self.walk = load_checkpoint_policy(
            env, WALK_CKPT, device
        )

        # Auxiliary environment for loading the
        # original Mimic actor architecture.
        cfg = load_env_cfg(TASK, play=True)
        cfg.scene.num_envs = 1

        cfg.commands[
            "reference_trajectory"
        ].trajectory_file = str(MOTION)

        cfg.commands[
            "reference_trajectory"
        ].debug_vis = False

        self.jump_env = ManagerBasedRlEnv(
            cfg=cfg, device=device
        )

        self.jump_wrapper = RslRlVecEnvWrapper(
            self.jump_env,
            clip_actions=load_rl_cfg(TASK).clip_actions
        )

        self.jump = load_checkpoint_policy(
            self.jump_wrapper,
            JUMP_CKPT,
            device,
            TASK
        )

        jump_robot = self.jump_env.scene["robot"]

        assert list(self.robot.joint_names) == list(
            jump_robot.joint_names
        ), "Joint order mismatch"

        # Load reference
        data = np.load(MOTION)

        names = data["joint_names"].astype(str).tolist()
        bodies = data["body_names"].astype(str).tolist()

        indices = [
            names.index(n)
            for n in self.robot.joint_names
        ]

        self.q = torch.tensor(
            data["joint_pos"][:, indices],
            dtype=torch.float32,
            device=device
        )

        self.dq = torch.tensor(
            data["joint_vel"][:, indices],
            dtype=torch.float32,
            device=device
        )

        self.anchor_name = cfg.commands[
            "reference_trajectory"
        ].anchor_body_name

        self.anchor_id = self.robot.body_names.index(
            self.anchor_name
        )

        self.ref_quat = torch.tensor(
            data["body_quat_w"][
                :, bodies.index(self.anchor_name)
            ],
            dtype=torch.float32,
            device=device
        )

        pelvis = data["body_pos_w"][
            :, bodies.index("pelvis")
        ]

        left = data["body_pos_w"][
            :, bodies.index("left_ankle_roll_link")
        ]

        right = data["body_pos_w"][
            :, bodies.index("right_ankle_roll_link")
        ]

        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        assert abs(fps - 50.0) < 1e-6

        direction = pelvis[-1, :2] - pelvis[0, :2]
        direction /= np.linalg.norm(direction)

        clearance = np.minimum(left[:, 2], right[:, 2])

        start = int(0.4 * fps)
        end = min(int(1.1 * fps) + 1, len(pelvis))

        peak = start + np.argmax(clearance[start:end])

        self.jump_distance = float(
            np.dot(
                pelvis[peak, :2] - pelvis[0, :2],
                direction
            )
        )

        self.trigger_y = (
            self.course.high_hurdle_y
            + self.jump_distance
            + SHIFT
        )

        ref_yaw = math.atan2(
            direction[1], direction[0]
        )

        delta = -math.pi / 2 - ref_yaw

        self.rotation = torch.tensor(
            [[math.cos(delta / 2), 0.0, 0.0,
              math.sin(delta / 2)]],
            dtype=torch.float32,
            device=device
        )

        self.reset()

        print("\n===== HYBRID V9-B =====")
        print("Walking:", WALK_CKPT)
        print("Jump:", JUMP_CKPT)
        print("Frames:", len(self.q))
        print("Duration:", len(self.q) / fps)
        print("Jump distance:", self.jump_distance)
        print("Trigger Y:", self.trigger_y)
        print("Hurdle Y:", self.course.high_hurdle_y)
        print("=======================\n")

    def reset(self):

        self.mode = "WALK"
        self.frame = 0
        self.attempted = False
        self.prev_step = -1

    def jump_observation(self):

        i = self.frame

        motion = torch.cat(
            [self.q[i:i+1], self.dq[i:i+1]],
            dim=-1
        )

        target_quat = quat_mul(
            self.rotation,
            self.ref_quat[i:i+1]
        )

        robot_quat = (
            self.robot.data.body_link_quat_w[
                :, self.anchor_id
            ]
        )

        relative_quat = quat_mul(
            quat_inv(robot_quat),
            target_quat
        )

        orientation = matrix_from_quat(
            relative_quat
        )[..., :2].reshape(1, -1)

        ang_vel = mdp.builtin_sensor(
            self.u,
            sensor_name="robot/imu_ang_vel"
        )

        joint_pos = mdp.joint_pos_rel(
            self.u, biased=True
        )

        joint_vel = mdp.joint_vel_rel(self.u)
        last_action = mdp.last_action(self.u)

        actor = torch.cat(
            [
                motion,
                orientation,
                ang_vel,
                joint_pos,
                joint_vel,
                last_action
            ],
            dim=-1
        )

        assert actor.shape == (1, 124), actor.shape
        assert torch.isfinite(actor).all()

        return actor

    @torch.inference_mode()
    def __call__(self, obs):

        step = int(self.u.episode_length_buf[0])

        if step < self.prev_step:
            self.reset()

        self.prev_step = step

        pos = (
            self.robot.data.root_link_pos_w
            - self.u.scene.env_origins
        )[0]

        x = float(pos[0])
        y = float(pos[1])
        z = float(pos[2])

        yaw = float(self.robot.data.heading_w[0])

        forward_speed = -float(
            self.robot.data.root_link_lin_vel_w[0, 1]
        )

        yaw_error = math.atan2(
            math.sin(yaw + math.pi / 2),
            math.cos(yaw + math.pi / 2)
        )

        if self.mode == "WALK":

            if (
                not self.attempted
                and abs(x) < 0.25
                and self.course.high_hurdle_y < y
                and y <= self.trigger_y
                and abs(yaw_error) < 0.30
                and z > 0.60
            ):
                self.mode = "JUMP"
                self.frame = 0
                self.attempted = True

                print(
                    f"[WALK -> JUMP] "
                    f"x={x:.3f} y={y:.3f} "
                    f"yaw={yaw:.3f} vx={forward_speed:.3f}"
                )

            else:
                return self.walk(obs)

        if self.mode == "JUMP":

            actor = self.jump_observation()

            jump_obs = (
                self.jump_wrapper.get_observations()
            )

            jump_obs["actor"] = actor

            action = self.jump(jump_obs)

            if self.frame % 10 == 0:
                print(
                    f"[JUMP] frame={self.frame} "
                    f"y={y:.3f} z={z:.3f}"
                )

            self.frame += 1

            if self.frame >= len(self.q):

                self.mode = "WALK"

                print(
                    f"[JUMP -> WALK] "
                    f"x={x:.3f} y={y:.3f} "
                    f"z={z:.3f}"
                )

            return action

        return self.walk(obs)


def make_policy(env, device):
    return HybridPolicy(env, device)

