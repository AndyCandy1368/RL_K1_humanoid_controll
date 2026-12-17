import os
import torch
import runpy
import mujoco
import numpy as np
import mjlab.tasks
import source.tasks

from pathlib import Path

torch.backends.cudnn.enabled = False
torch.manual_seed(7)
np.random.seed(7)

TASK = "Cyclo-Mimic-K1-Rev1-Dance1"

# ==========================================
# 1. Hurdle configuration
# ==========================================

HEIGHT = float(os.getenv("HURDLE_HEIGHT", "0.35"))
WIDTH = 1.192
THICKNESS = 0.10
SHIFT = float(os.getenv("HURDLE_SHIFT", "0.0"))

# ==========================================
# 2. Load V10 checkpoint
# ==========================================

root = Path(
    "logs/rsl_rl/k1_motion_prior_hurdle_v10_original/"
    "2026-12-16_17-20-43"
)

ckpt = max(
    root.rglob("model_*.pt"),
    key=lambda p: (
        int(p.stem.split("_")[-1]),
        p.stat().st_mtime
    )
)

motion = Path.home() / (
    "kw_rl_termprj_2026/mission/"
    "k1_motion_prior_hurdle_v10/"
    "motions/hurdle_v10.npz"
)

if os.getenv("V10_CHECKPOINT"):
    ckpt = Path(os.environ["V10_CHECKPOINT"]).expanduser().resolve()

assert ckpt.is_file(), ckpt

print("[CHECKPOINT]", ckpt)
print("[MOTION]", motion)

# ==========================================
# 3. Calculate hurdle position
# ==========================================

data = np.load(motion)

names = data["body_names"].astype(str).tolist()
pos = data["body_pos_w"]
fps = float(np.asarray(data["fps"]).reshape(-1)[0])

pelvis = pos[:, names.index("pelvis")]

left_foot = pos[:, names.index("left_ankle_roll_link")]
right_foot = pos[:, names.index("right_ankle_roll_link")]

clearance = np.minimum(
    left_foot[:, 2],
    right_foot[:, 2]
)

# V10 jump phase: 0.4 ~ 1.1 seconds
start = int(2.4 * fps)
end = min(int(3.1 * fps) + 1, len(pos))

frame = start + np.argmax(clearance[start:end])

direction = pelvis[-1, :2] - pelvis[0, :2]
direction /= np.linalg.norm(direction)

center = pelvis[frame, :2] + SHIFT * direction

yaw = np.arctan2(direction[1], direction[0])

quat = [
    np.cos(yaw / 2),
    0.0,
    0.0,
    np.sin(yaw / 2)
]

distance = np.dot(
    center - pelvis[0, :2],
    direction
)

print("\n========== V10 HURDLE CONFIG ==========")
print("Reference frame:", frame)
print("Reference time:", frame / fps)
print("Center XY:", center)
print("Forward distance:", distance)
print("Left ankle height:", left_foot[frame, 2])
print("Right ankle height:", right_foot[frame, 2])
print("Minimum ankle height:", clearance[frame])
print("Height:", HEIGHT)
print("Width:", WIDTH)
print("Thickness:", THICKNESS)
print("Forward shift:", SHIFT)
print("========================================\n")

# ==========================================
# 4. Add physical hurdle
# ==========================================

mod = runpy.run_path(
    "scripts/reinforcement_learning/play.py"
)

run_play = mod["run_play"]

original_load_env_cfg = run_play.__globals__["load_env_cfg"]


def load_hurdle_env_cfg(task_id, play=False):

    cfg = original_load_env_cfg(task_id, play=play)

    cfg.scene.num_envs = 1

    command = cfg.commands["reference_trajectory"]

    command.start_from_zero = True
    command.debug_vis = False

    command.reset_pose_noise = {
        k: (0.0, 0.0)
        for k in command.reset_pose_noise
    }

    command.reset_velocity_noise = {
        k: (0.0, 0.0)
        for k in command.reset_velocity_noise
    }

    command.reset_joint_position_noise = (0.0, 0.0)

    for event in (
        "push_robot",
        "physics_material",
        "joint_home_offset_noise",
        "torso_com_offset_noise",
    ):
        cfg.events.pop(event, None)

    previous_spec_fn = cfg.scene.spec_fn

    def add_hurdle(spec):

        if previous_spec_fn is not None:
            previous_spec_fn(spec)

        if HEIGHT <= 0:
            return

        spec.worldbody.add_geom(
            name="v10_high_hurdle",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[
                float(center[0]),
                float(center[1]),
                HEIGHT / 2
            ],
            quat=quat,
            size=[
                THICKNESS / 2,
                WIDTH / 2,
                HEIGHT / 2
            ],
            rgba=[0.85, 0.25, 0.10, 1.0],
            friction=[1.0, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
            condim=3
        )

        print("[V10] Physical hurdle added.")

    cfg.scene.spec_fn = add_hurdle

    return cfg


run_play.__globals__["load_env_cfg"] = load_hurdle_env_cfg

# ==========================================
# 5. Run trained policy
# ==========================================

cfg = mod["PlayConfig"](
    motion_file=str(motion),
    checkpoint_file=str(ckpt),
    num_envs=1,
    viewer="native",
    viewer_distance=6.0,
    viewer_elevation=12.0,
    viewer_azimuth=0.0,
    export_policy=False
)

run_play(TASK, cfg)
