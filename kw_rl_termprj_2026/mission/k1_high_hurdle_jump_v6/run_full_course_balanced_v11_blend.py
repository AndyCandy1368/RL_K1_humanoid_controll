import os
import torch

import run_full_course_balanced_v10_blend as base


class FullCourseV11(base.FullCourseV10):

    def __init__(self, env, device, a):

        super().__init__(env, device, a)

        self.walk_run_blend = float(
            os.getenv("WALK_RUN_BLEND_SEC", "0.4")
        )

        assert self.walk_run_blend > 0

        print(
            f"[V11 READY] WALK -> RUN blend="
            f"{self.walk_run_blend:.2f}s",
            flush=True
        )

    @torch.inference_mode()
    def __call__(self, obs):

        stamp = int(self.u.common_step_counter)
        ep = int(self.u.episode_length_buf[0])

        if (
            stamp == self.stamp10
            and self.cached10 is not None
            and ep >= self.prev_ep10
        ):
            return self.cached10

        action = super().__call__(obs).clone()

        # Walking -> Running transition
        if (
            self.stage == "COURSE"
            and int(self.low_mode[0]) == 1
            and int(self.low_count[0]) == 0
        ):

            elapsed = (
                ep - int(self.low_entry[0])
            ) * self.dt

            if 0 <= elapsed < self.walk_run_blend:

                s = min(
                    elapsed / self.walk_run_blend,
                    1.0
                )

                alpha = s * s * (3.0 - 2.0 * s)

                walk_action = self.walk(obs)

                action = (
                    (1.0 - alpha) * walk_action
                    + alpha * action
                )

                print(
                    f"[WALK RUN BLEND] "
                    f"t={elapsed:.3f}s "
                    f"walk={1-alpha:.3f} "
                    f"run={alpha:.3f}",
                    flush=True
                )

        assert torch.isfinite(action).all()

        self.cached10 = action

        return action


def make_policy(env, device):

    return FullCourseV11(
        env, device, base.old.OPTIONS
    )


if __name__ == "__main__":

    base.old.main()
