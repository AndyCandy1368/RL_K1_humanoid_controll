import sys
from pathlib import Path

import torch

import run_full_course_running900 as old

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
            "WALK -> RUN900 -> WALK -> V9B -> WALK",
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

        action = self.v9(obs)

        if not torch.isfinite(action).all():
            raise RuntimeError("Nonfinite hybrid action")

        self.hybrid_stamp = stamp
        self.hybrid_cached = action

        return action


def make_policy(env, device):

    return FullCourseV9B(
        env,
        device,
        old.OPTIONS
    )


if __name__ == "__main__":
    old.main()

