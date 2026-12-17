import os
import runpy
from pathlib import Path

import torch
import numpy as np
import mujoco

import mjlab.tasks
import source.tasks

torch.backends.cudnn.enabled = False

ROOT = Path.home() / "kw_rl_termprj_2026"
V10 = ROOT / "mission/k1_motion_prior_hurdle_v10"

CHECKPOINT = (
    ROOT / "third_party/cyclo_mjlab/logs/rsl_rl"
    / "k1_motion_prior_hurdle_v9b"
    / "2026-12-14_16-55-43/model_9999.pt"
)

MOTION = V10 / "motions/hurdle_v10.npz"

CHECKPOINT = Path(
    os.getenv("V10_CHECKPOINT", str(CHECKPOINT))
).expanduser().resolve()

assert CHECKPOINT.is_file(), CHECKPOINT
assert MOTION.is_file(), MOTION

HEIGHT = 0.35
WIDTH = 1.192
THICKNESS = 0.10

# ==========================================
# 1. Reference geometry
# ==========================================

d = np.load(MOTION)

names = d["body_names"].astype(str).tolist()
pos = d["body_pos_w"]

pelvis = pos[:, names.index("pelvis")]
lf = pos[:, names.index("left_ankle_roll_link")]
rf = pos[:, names.index("right_ankle_roll_link")]

fps = float(d["fps"].reshape(-1)[0])

direction = pelvis[-1, :2] - pelvis[0, :2]
direction /= np.linalg.norm(direction)

clearance = np.minimum(lf[:, 2], rf[:, 2])

frame = 120 + np.argmax(clearance[120:156])
center = pelvis[frame, :2]

distance = np.dot(
    center - pelvis[0, :2],
    direction
)

yaw = np.arctan2(direction[1], direction[0])

quat = [
    float(np.cos(yaw / 2)),
    0.0,
    0.0,
    float(np.sin(yaw / 2))
]

print("\n===== V10 REFERENCE =====")
print("Frames:", len(pelvis))
print("FPS:", fps)
print("Jump frame:", frame)
print("Hurdle distance:", distance)
print("Checkpoint:", CHECKPOINT)
print("=========================\n")

# ==========================================
# 2. Load original training script
# ==========================================

import sys
import importlib.util

train_path = (
    ROOT / "third_party/cyclo_mjlab"
    / "scripts/reinforcement_learning/train.py"
)

module_name = "v10_original_train"

spec = importlib.util.spec_from_file_location(
    module_name,
    train_path
)

train_module = importlib.util.module_from_spec(spec)

sys.modules[module_name] = train_module

spec.loader.exec_module(train_module)

mod = vars(train_module)
g = mod["run_train"].__globals__

OriginalEnv = g["ManagerBasedRlEnv"]
original_runner_loader = g["load_runner_cls"]
DefaultRunner = g["MjlabOnPolicyRunner"]

# ==========================================
# 3. Physical hurdle environment
# ==========================================

def create_env(cfg, *args, **kwargs):

    cfg.scene.env_spacing = 0.0

    command = cfg.commands["reference_trajectory"]
    command.trajectory_file = str(MOTION)

    # Preserve native reference-state sampling.
    command.start_from_zero = (
        os.getenv("V10_START_ZERO", "0") == "1"
    )

    print("[V10] Start from zero:", command.start_from_zero)

    previous_spec_fn = cfg.scene.spec_fn

    def add_hurdle(spec):

        if previous_spec_fn is not None:
            previous_spec_fn(spec)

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

    cfg.scene.spec_fn = add_hurdle

    env = OriginalEnv(cfg, *args, **kwargs)

    print("\n===== V10 GEOMETRY AUDIT =====")

    model = env.sim.mj_model

    ids = []

    for i in range(model.ngeom):

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        )

        if name and "v10_high_hurdle" in name:
            ids.append(i)
            print("Hurdle:", name)
            print("Position:", model.geom_pos[i])
            print("Size:", model.geom_size[i])

    print("Hurdle geom count:", len(ids))
    print("Environment count:", env.num_envs)
    print("Environment origins:")
    print(env.scene.env_origins[:8])

    origins = env.scene.env_origins

    if not torch.allclose(origins, torch.zeros_like(origins)):
        env.close()
        raise RuntimeError("V10 environment origins are not zero")

    print("[AUDIT] ZERO ORIGINS PASS")

    if not ids:
        env.close()
        raise RuntimeError("Physical hurdle not found")

    print("==============================\n")

    return env

g["ManagerBasedRlEnv"] = create_env

# ==========================================
# 4. Load pretrained Actor and Critic
# ==========================================

def load_runner_cls(task_id):

    base_cls = original_runner_loader(task_id)

    if base_cls is None:
        base_cls = DefaultRunner

    class V10Runner(base_cls):

        def __init__(self, *args, **kwargs):

            super().__init__(*args, **kwargs)

            checkpoint = torch.load(
                CHECKPOINT,
                map_location="cpu",
                weights_only=False
            )

            actor = checkpoint["actor_state_dict"].copy()
            critic = checkpoint["critic_state_dict"].copy()

            if "std" in actor:
                actor["distribution.std_param"] = actor.pop("std")

            if "log_std" in actor:
                actor["distribution.log_std_param"] = actor.pop("log_std")

            self.alg.actor.load_state_dict(
                actor,
                strict=True
            )

            self.alg.critic.load_state_dict(
                critic,
                strict=True
            )

            print("\n===== V10 CHECKPOINT AUDIT =====")
            print("Actor: STRICT LOAD PASS")
            print("Critic: STRICT LOAD PASS")
            print("Optimizer: NEW")
            print("Iteration: NEW")
            print("Environment counter: NEW")
            print("================================\n")

            if os.getenv("V10_PREFLIGHT", "0") == "1":
                print("[PREFLIGHT COMPLETE]")
                self.env.close()
                raise SystemExit(0)

    return V10Runner

g["load_runner_cls"] = load_runner_cls

# ==========================================
# 5. Original CLI entry point
# ==========================================

mod["main"]()
