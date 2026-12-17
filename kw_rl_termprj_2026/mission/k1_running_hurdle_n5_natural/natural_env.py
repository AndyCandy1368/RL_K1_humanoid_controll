from copy import deepcopy
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import smooth_env as base
import smooth_rewards as sr
import natural_rewards as nr


def make_env(speed=2., height=.143, play=False):

    cfg = base.make_env(speed, height, play)

    # -----------------------------------
    # 1. Upright running
    # -----------------------------------
    cfg.rewards["natural_upright"] = RewardTermCfg(
        func=nr.upright_running,
        weight=-1.5,
    )

    # -----------------------------------
    # 2. Arm-leg coordination
    # -----------------------------------
    cfg.rewards["smooth_arm_leg"].func = (
        nr.arm_leg_natural
    )

    cfg.rewards["smooth_arm_leg"].weight = 0.60

    # -----------------------------------
    # 3. Excessive arm movement
    # -----------------------------------
    cfg.rewards["natural_arm_excess"] = RewardTermCfg(
        func=nr.arm_excess,
        weight=-0.50,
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

    # -----------------------------------
    # 4. Lateral stability
    # -----------------------------------
    cfg.rewards["natural_lateral"] = RewardTermCfg(
        func=nr.lateral_stability,
        weight=-0.50,
    )

    # -----------------------------------
    # 5. Action smoothness
    # -----------------------------------
    for name in ("action_rate", "action_rate_l2"):

        if name not in cfg.rewards:
            continue

        term = cfg.rewards[name]

        assert term.weight <= 0

        cfg.rewards["smooth_extra_" + name] = (
            RewardTermCfg(
                func=sr.gated_penalty(term.func),
                weight=term.weight * 1.2,
                params=deepcopy(term.params),
            )
        )

    # -----------------------------------
    # 6. Joint acceleration
    # -----------------------------------
    acc_names = (
        "joint_acc",
        "joint_acc_l2",
        "dof_acc",
        "dof_acc_l2",
    )

    matched = []

    for name in acc_names:

        if name not in cfg.rewards:
            continue

        term = cfg.rewards[name]

        assert term.weight <= 0

        cfg.rewards["smooth_extra_" + name] = (
            RewardTermCfg(
                func=sr.gated_penalty(term.func),
                weight=term.weight * 0.75,
                params=deepcopy(term.params),
            )
        )

        matched.append(name)

    print("[N5] Acceleration terms:", matched)

    if not matched:
        print("[WARNING] No acceleration term found")

    # -----------------------------------
    # 7. Preserve hurdle task rewards
    # -----------------------------------
    # N5: prioritize natural locomotion over clean clearance
    weights = {
        "rh_pass_event": 8.0,
        "rh_clean_event": 0.0,
        "rh_clearance": 0.0,
        "rh_collision": -0.5,
    }

    for name, weight in weights.items():
        assert name in cfg.rewards, name
        cfg.rewards[name].weight = weight

    cfg.rewards["natural_joint_range"] = RewardTermCfg(
        func=nr.natural_joint_range,
        weight=-1.0,
    )

    print("\n===== N5 NATURAL REWARDS =====")

    for name, term in cfg.rewards.items():
        print(f"{name:40s} {term.weight:12.6f}")

    print("[N5] Hurdle collision and clearance rewards reduced")
    print("[N5] Original observations preserved")
    print("[N5] Original actions preserved")

    return cfg
