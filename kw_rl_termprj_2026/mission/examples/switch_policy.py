"""Example: a custom policy that switches between two pretrained policies.

  python scripts/run_course.py --policy examples/switch_policy.py:make_policy

Uses the flat-ground policy on the flat parts of the course and the stairs
policy everywhere else. A starting point for "several policies + a switch"
designs (see the README's problem-definition examples).
"""

import torch

from k1_course import CourseCfg, OnnxPolicy
from k1_course.policy import POLICY_DIR


def make_policy(env, device):
  course = CourseCfg()
  flat = OnnxPolicy(POLICY_DIR / "k1_flat.onnx", device)
  stairs = OnnxPolicy(POLICY_DIR / "k1_stairs.onnx", device)
  robot = env.unwrapped.scene["robot"]
  origins = env.unwrapped.scene.env_origins

  def on_stairs_or_rough(x, y):
    w = course.half_w
    rough = abs(y) <= w + 0.5 and course.rough_x0 - 0.5 <= x <= course.rough_x1 + 0.5
    stairs = abs(x - course.L) <= w + 0.5 and course.stairs_y0 - 0.5 <= y <= course.stairs_y1 + 0.5
    return rough or stairs

  def policy(obs):
    pos = (robot.data.root_link_pos_w - origins).cpu().numpy()
    a_flat, a_stairs = flat(obs), stairs(obs)
    use_stairs = torch.tensor([on_stairs_or_rough(p[0], p[1]) for p in pos], device=a_flat.device)
    return torch.where(use_stairs[:, None], a_stairs, a_flat)

  return policy
