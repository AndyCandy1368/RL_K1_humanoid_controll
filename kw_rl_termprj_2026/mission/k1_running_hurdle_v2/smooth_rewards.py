import torch
import hurdle_core as hc
import hurdle_env as he


def flat_gate(env):
    """Relax motion constraints near hurdles."""
    s = he.state(env)

    x = (
        env.scene["robot"].data.root_link_pos_w
        - env.scene.env_origins
    )[:, 0]

    centers = torch.as_tensor(
        he.CENTERS, device=env.device
    )

    distance = (
        x[:, None] - centers[None, :]
    ).abs().amin(dim=1)

    gate = ((distance - 0.25) / 0.65).clamp(0., 1.)

    return 0.2 + 0.8 * gate


def arm_leg_coordination(env, asset_cfg):
    robot = env.scene["robot"]
    ids = asset_cfg.joint_ids

    q = (
        robot.data.joint_pos[:, ids]
        - robot.data.default_joint_pos[:, ids]
    )

    left_hip = q[:, 0]
    right_hip = q[:, 1]
    left_arm = q[:, 2]
    right_arm = q[:, 3]

    error = (
        (left_arm + 0.5 * left_hip).square()
        + (right_arm + 0.5 * right_hip).square()
    )

    reward = torch.exp(-error / 0.25)

    return reward * flat_gate(env)


def arm_symmetry(env, asset_cfg):
    robot = env.scene["robot"]
    ids = asset_cfg.joint_ids

    q = (
        robot.data.joint_pos[:, ids]
        - robot.data.default_joint_pos[:, ids]
    )

    return (
        (q[:, 0] + q[:, 1]).square()
        * flat_gate(env)
    )


def landing_stability(env):
    robot = env.scene["robot"].data

    contact = (
        env.scene["feet_ground_contact"]
        .data.found.reshape(env.num_envs, -1) > 0
    ).any(dim=1)

    previous = getattr(
        env, "_smooth_previous_contact",
        torch.zeros_like(contact)
    )

    timer = getattr(
        env, "_smooth_landing_timer",
        torch.zeros(env.num_envs, device=env.device)
    )

    reset = env.episode_length_buf <= 1
    touchdown = contact & ~previous & ~reset

    timer = torch.where(
        touchdown,
        torch.full_like(timer, 0.10),
        (timer - env.step_dt).clamp_min(0.)
    )

    timer = torch.where(
        reset, torch.zeros_like(timer), timer
    )

    env._smooth_previous_contact = contact.clone()
    env._smooth_landing_timer = timer

    gravity = robot.projected_gravity_b

    tilt = gravity[:, :2].square().sum(dim=1)

    lateral = robot.root_link_lin_vel_w[:, 1].square()

    return (
        tilt + 0.5 * lateral
    ) * (timer > 0).float()


def gated_penalty(func):
    def wrapped(env, **kwargs):
        return func(env, **kwargs) * flat_gate(env)
    return wrapped
