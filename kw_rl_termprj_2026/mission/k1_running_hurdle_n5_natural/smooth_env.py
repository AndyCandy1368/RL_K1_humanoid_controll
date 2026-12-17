from copy import deepcopy
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import hurdle_env as base
import smooth_rewards as sr


def make_env(speed=2., height=.143, play=False):

    cfg = base.make_env(speed, height, play)

    print("\n===== ORIGINAL REWARDS =====")

    for name, term in cfg.rewards.items():
        print(f"{name:40s} {term.weight:10.5f}")

    print("\n===== SMOOTHNESS UPDATES =====")

    groups = [
        (
            ("action_rate", "action_rate_l2"),
            1.5,
            True
        ),
        (
            ("joint_acc", "joint_acc_l2"),
            1.5,
            True
        ),
        (
            ("ang_vel_xy", "ang_vel_xy_l2"),
            1.2,
            True
        ),
        (
            ("foot_slip", "feet_slip",
             "foot_slide", "feet_slide"),
            1.5,
            False
        ),
    ]

    for aliases, factor, gate in groups:

        matches = [
            name for name in cfg.rewards
            if name in aliases
        ]

        if not matches:
            print(f"[WARNING] No matching term: {aliases}")
            continue

        for name in matches:
            term = cfg.rewards[name]

            old = term.weight
            assert old <= 0, (name, old)

            if gate:
                # Preserve the original penalty everywhere.
                # Add only the extra penalty with spatial gating.
                cfg.rewards["smooth_extra_" + name] = (
                    RewardTermCfg(
                        func=sr.gated_penalty(term.func),
                        weight=old * (factor - 1.),
                        params=deepcopy(term.params),
                    )
                )
            else:
                term.weight *= factor

            print(
                f"[UPDATE] {name}: "
                f"{old:.5f} -> {old * factor:.5f}"
            )

    cfg.rewards["gait_contact_swing_tracking"].weight = 0.20

    cfg.rewards["smooth_arm_leg"] = RewardTermCfg(
        func=sr.arm_leg_coordination,
        weight=0.30,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=(
                    "left_hip_pitch_joint",
                    "right_hip_pitch_joint",
                    "left_shoulder_pitch_joint",
                    "right_shoulder_pitch_joint",
                ),
                preserve_order=True,
            )
        },
    )

    cfg.rewards["smooth_arm_symmetry"] = RewardTermCfg(
        func=sr.arm_symmetry,
        weight=-0.10,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=(
                    "left_shoulder_pitch_joint",
                    "right_shoulder_pitch_joint",
                ),
                preserve_order=True,
            )
        },
    )

    cfg.rewards["smooth_landing"] = RewardTermCfg(
        func=sr.landing_stability,
        weight=-0.30,
    )

    print("\n===== FINAL V2 REWARDS =====")

    for name, term in cfg.rewards.items():
        print(f"{name:40s} {term.weight:10.5f}")

    print("[V2] Original observations/actions preserved")
    print("[V2] Hurdle task rewards preserved")

    return cfg
