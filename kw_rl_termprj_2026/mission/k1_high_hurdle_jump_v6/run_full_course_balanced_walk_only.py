import os
import math
import torch

import run_full_course_balanced as base

old = base.old

WALK_SPEED = float(os.environ.get("LOW_WALK_SPEED", "1.2"))

assert 0.5 <= WALK_SPEED <= 1.5

@torch.inference_mode()
def walking_low_only(self, obs):

    stamp = int(self.u.common_step_counter)

    if self.low_stamp == stamp and self.low_cached is not None:
        return self.low_cached

    # 기존 Walking 정책 및 초기화 로직 유지
    act = old.Composite.__call__(self, obs).clone()

    root, feet, bottom, lo, hi, g, hit, vel, yaw = self.geometry()

    root = root.clone()
    root[:, 0] += self.low_shift
    lo = lo + self.low_shift

    first = self.low_centers[0]
    last = self.low_centers[-1]

    distance = first - root[:, 0]

    # 낮은 허들 구간에서만 빠른 Walking 적용
    mask = (
        (distance <= 1.5)
        & (root[:, 0] <= last + 0.35)
        & (root[:, 1].abs() < 0.45)
        & (yaw.abs() < 0.30)
        & (root[:, 2] > 0.45)
        & (self.mode == 0)
    )

    entered = mask & (self.low_mode == 0)

    self.low_mode[entered] = 1

    for i in entered.nonzero().flatten().tolist():
        print(
            f"[WALK LOW START env={i}] "
            f"speed={WALK_SPEED:.2f}m/s",
            flush=True
        )

    passed = old.low_pass(
        self.low_count,
        root,
        lo,
        self.low_centers,
        self.low_mode == 1
    )

    self.low_count += passed.long()

    for i in passed.nonzero().flatten().tolist():
        print(
            f"[WALK LOW PASS env={i}] "
            f"{int(self.low_count[i])}/3 "
            f"vx={float(vel[i,0]):.3f}",
            flush=True
        )

    if mask.any():

        sp = obs.clone()
        x = sp["actor"]

        vx = torch.full_like(yaw, WALK_SPEED)

        x[mask, 6] = vx[mask]

        x[mask, 7] = old.low_lateral(
            root[:, 1],
            vel[:, 1],
            yaw,
            vx
        )[mask]

        x[mask, 8] = (-yaw).clamp(-0.8, 0.8)[mask]

        # Running Actor 대신 기존 Walking Actor 사용
        wa = self.walk(sp)
        act[mask] = wa[mask]

    finished = (
        (self.low_mode == 1)
        & (root[:, 0] > last + 0.35)
    )

    self.low_mode[finished] = 3

    for i in finished.nonzero().flatten().tolist():
        print(
            f"[WALK LOW END env={i}] "
            f"passed={int(self.low_count[i])}/3",
            flush=True
        )

    if not torch.isfinite(act).all():
        raise RuntimeError("Nonfinite walking action")

    self.low_stamp = stamp
    self.low_cached = act

    return act


# 낮은 허들 제어기만 교체
old.FullComposite.__call__ = walking_low_only


def make_policy(env, device):
    return base.FullCourseV9B(
        env,
        device,
        old.OPTIONS
    )


if __name__ == "__main__":
    print(
        f"[WALK ONLY TEST] Low hurdle speed={WALK_SPEED}",
        flush=True
    )
    old.main()
