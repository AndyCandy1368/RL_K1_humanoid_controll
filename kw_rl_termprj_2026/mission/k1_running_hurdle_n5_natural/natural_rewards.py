import torch
import smooth_rewards as sr


def upright_running(env):
    """
    Allow moderate forward lean during running.
    Penalize excessive pitch and roll.
    """
    robot = env.scene["robot"].data
    gravity = robot.projected_gravity_b

    pitch = torch.atan2(
        gravity[:, 0],
        -gravity[:, 2]
    )

    roll = torch.atan2(
        gravity[:, 1],
        -gravity[:, 2]
    )

    pitch_excess = (
        pitch.abs() - 0.25
    ).clamp_min(0.)

    roll_excess = (
        roll.abs() - 0.12
    ).clamp_min(0.)

    penalty = (
        pitch_excess.square()
        + 2.0 * roll_excess.square()
    )

    return penalty * sr.flat_gate(env)


def arm_leg_natural(env, asset_cfg):
    """
    Coordinate arm and leg position and velocity.
    """
    robot = env.scene["robot"].data
    ids = asset_cfg.joint_ids

    q = (
        robot.joint_pos[:, ids]
        - robot.default_joint_pos[:, ids]
    )

    dq = robot.joint_vel[:, ids]

    lh, rh, la, ra = q.unbind(dim=1)
    dlh, drh, dla, dra = dq.unbind(dim=1)

    position_error = (
        (la + 0.5 * lh).square()
        + (ra + 0.5 * rh).square()
    )

    velocity_error = (
        (dla + 0.5 * dlh).square()
        + (dra + 0.5 * drh).square()
    )

    position_score = torch.exp(
        -position_error / 0.25
    )

    velocity_score = torch.exp(
        -velocity_error / 16.0
    )

    return (
        0.6 * position_score
        + 0.4 * velocity_score
    ) * sr.flat_gate(env)


def arm_excess(env, asset_cfg):
    """
    Allow arm swing but discourage extreme shoulder pitch.
    """
    robot = env.scene["robot"].data
    ids = asset_cfg.joint_ids

    q = (
        robot.joint_pos[:, ids]
        - robot.default_joint_pos[:, ids]
    )

    excess = (
        q.abs() - 0.65
    ).clamp_min(0.)

    return (
        excess.square().sum(dim=1)
        * sr.flat_gate(env)
    )


def lateral_stability(env):
    robot = env.scene["robot"].data

    vy = robot.root_link_lin_vel_w[:, 1]

    return (
        vy.square()
        * sr.flat_gate(env)
    )


def natural_joint_range(env):
    """
    Penalize excessive joint deviation from default posture.
    Allow larger movements near hurdles.
    """
    robot = env.scene["robot"].data

    q = robot.joint_pos - robot.default_joint_pos

    # Soft allowance, not a physical joint limit.
    excess = (q.abs() - 0.85).clamp_min(0.0)

    penalty = excess.square().sum(dim=1)

    gate = 0.25 + 0.75 * sr.flat_gate(env)

    return penalty * gate
