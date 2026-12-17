import sys
from pathlib import Path

import torch

import run_full_course_running_natural_dynamic as old

V9 = (
    Path.home()
    / "kw_rl_termprj_2026/mission"
    / "k1_motion_prior_hurdle_v9"
)

sys.path.insert(0, str(V9))

import hybrid_policy_v9b as v9


# Disable only the previous high-hurdle state machine.
# Preserve the original walking actor.
@torch.inference_mode()
def walking_only(self, obs):

    ep = self.u.episode_length_buf

    self.clear(ep < self.last_ep)
    self.last_ep.copy_(ep)

    return self.walk(obs)


old.Composite.__call__ = walking_only

def final_low_observation(count, root, feet, yaw, centers):

    done = count >= 3

    spacing = centers[-1] - centers[-2]

    real_center = centers[count.clamp_max(2)]

    virtual_index = torch.floor(
        (root[:, 0] - centers[-1]) / spacing
    ).clamp_min(0.) + 1.

    virtual_center = (
        centers[-1] + virtual_index * spacing
    )

    center = torch.where(
        done, virtual_center, real_center
    )

    front = center - .05

    def distance(x):
        return (front - x).clamp(-2., 2.)

    return torch.stack((
        distance(root[:, 0]),
        torch.atan2(-torch.sin(yaw), torch.cos(yaw)),
        torch.full_like(yaw, .143),
        torch.full_like(yaw, .10),
        distance(feet[:, 0, 0]),
        distance(feet[:, 1, 0])
    ), -1)


old.low_observation = final_low_observation




class FullCourseV9B(old.FullComposite):

    def __init__(self, env, device, a):

        super().__init__(env, device, a)

        # Reuse the already-loaded walking actor.
        # The original course uses 86D observations.
        original_loader = v9.load_checkpoint_policy

        def compatible_loader(
            target_env, path, target_device, task_id=None
        ):
            if task_id is None:
                return self.walk

            return original_loader(
                target_env,
                path,
                target_device,
                task_id
            )

        v9.load_checkpoint_policy = compatible_loader

        try:
            self.v9 = v9.HybridPolicy(env, device)
        finally:
            v9.load_checkpoint_policy = original_loader

        self.hybrid_stamp = -1
        self.hybrid_cached = None

        print(
            "[FULL COURSE READY] "
            "WALK -> RUN NATURAL V4 -> V9B FINAL -> WALK",
            flush=True
        )

    def reset(self):

        super().reset()

        if hasattr(self, "v9"):
            self.v9.reset()

        self.hybrid_stamp = -1
        self.hybrid_cached = None

    @torch.inference_mode()
    def __call__(self, obs):

        stamp = int(self.u.common_step_counter)

        if (
            self.hybrid_stamp == stamp
            and self.hybrid_cached is not None
        ):
            return self.hybrid_cached

        # Original walking + low-hurdle running.
        # Keep the trained running policy after low hurdle 3.
        keep_running = (
            (self.low_count == 3)
            & (self.low_mode == 2)
        )

        self.low_mode[keep_running] = 1

        action = super().__call__(obs).clone()

        # V9-B fallback must preserve the original action,
        # including running and blending.
        self.v9.walk = lambda _: action

        previous_mode = self.v9.mode

        action = self.v9(obs)

        if previous_mode != "JUMP" and self.v9.mode == "JUMP":
            self.low_mode[:] = 3

            print(
                "[FINAL HANDOFF] RUNNING NATURAL V4 -> V9B JUMP",
                flush=True
            )

        if previous_mode == "JUMP" and self.v9.mode == "WALK":
            self.low_mode[:] = 3

            print(
                "[FINAL HANDOFF] V9B JUMP -> WALK",
                flush=True
            )

        if not torch.isfinite(action).all():
            raise RuntimeError("Nonfinite hybrid action")

        self.hybrid_stamp = stamp
        self.hybrid_cached = action

        return action


def make_policy(env, device):

    policy = FullCourseV9B(
        env,
        device,
        old.OPTIONS
    )

    def safe_policy(obs):
        action = policy(obs)
        with torch.inference_mode(False):
            return action.clone()

    safe_policy.reset = policy.reset
    return safe_policy



import k1_course
import k1_course.follower as official_follower
from balanced_walk_follower import CourseFollower as FastFollower

k1_course.CourseFollower = FastFollower
official_follower.CourseFollower = FastFollower

print("[BALANCED WALK] flat=0.8 rough=0.5 stairs=0.4 zigzag=0.5 soccer=0.6",
      flush=True)

if __name__ == "__main__":
    old.main()

