"""Run the K1 mission-race course.

  python scripts/run_course.py                     # reference follower + viewer
  python scripts/run_course.py --teleop            # drive with the keyboard
  python scripts/run_course.py --onnx my.onnx      # your exported actor
  python scripts/run_course.py --checkpoint-file logs/.../model_XXXX.pt
  python scripts/run_course.py --policy my_policy.py:make_policy
  python scripts/run_course.py --driver my_driver.py:make_driver
  python scripts/run_course.py --no-viewer --runs 16          # headless statistics

Viewer keys: R respawn, Enter new run, Space pause, -/= speed.
Results go to the console and logs/course_runs.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

import k1_course
from k1_course import (
  DEFAULT_ONNX, CourseCfg, CourseController, CourseFollower, OnnxPolicy, Referee, RefereeCfg,
  Teleop, load_checkpoint_policy, load_custom_policy, make_course_env_cfg, summarize,
)
from k1_course.policy import load_object
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

MISSION_ROOT = Path(__file__).resolve().parents[1]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  g = p.add_argument_group("policy (pick one; default: pretrained stairs ONNX)")
  g.add_argument("--onnx", type=Path, default=None, help="ONNX actor: obs['actor'] -> actions")
  g.add_argument("--checkpoint-file", type=Path, default=None, help="rsl_rl .pt checkpoint")
  g.add_argument("--checkpoint-task", default=None, help=f"task of the checkpoint (default {k1_course.POLICY_TASK_ID})")
  g.add_argument("--policy", default=None, help="custom policy factory 'module:fn' or 'file.py:fn', fn(env, device)")
  g = p.add_argument_group("driver (default: reference follower)")
  g.add_argument("--teleop", action="store_true", help="keyboard driving (K1 Teleop window)")
  g.add_argument("--driver", default=None, help="custom driver factory 'module:fn' or 'file.py:fn', fn(course, env_id)")
  g.add_argument("--speed-scale", type=float, default=1.0, help="reference follower: scale section speeds")
  g = p.add_argument_group("run")
  g.add_argument("--no-viewer", action="store_true", help="headless runs + statistics")
  g.add_argument("--runs", type=int, default=8, help="parallel runs with --no-viewer")
  g.add_argument("--fall", choices=("respawn", "dnf"), default=None,
                 help="after a fall: respawn (default with viewer; R key) or dnf (default headless)")
  g.add_argument("--auto-respawn", type=float, default=None, metavar="SEC",
                 help="respawn automatically after SEC seconds on the ground (headless default 1.0 with --fall respawn)")
  g.add_argument("--spawn-noise", type=float, default=None, help="spawn xy noise [m] (default 0 viewer, 0.05 headless)")
  g.add_argument("--max-lap-time", type=float, default=600.0)
  g = p.add_argument_group("course (for experiments; evaluation uses the defaults)")
  g.add_argument("--L", type=float, default=None, help="loop side length [m]")
  g.add_argument("--low-hurdle-height", type=float, default=None, help="0 disables")
  g.add_argument("--high-hurdle-height", type=float, default=None, help="0 disables")
  g = p.add_argument_group("output")
  g.add_argument("--csv", type=Path, default=MISSION_ROOT / "logs/course_runs.csv")
  g.add_argument("--quiet", action="store_true")
  g.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()
  sys.stdout.reconfigure(line_buffering=True)

  over = dict(L=a.L, low_hurdle_height=a.low_hurdle_height, high_hurdle_height=a.high_hurdle_height)
  course = replace(CourseCfg(), **{k: v for k, v in over.items() if v is not None})

  headless = a.no_viewer
  if a.teleop and headless:
    sys.exit("--teleop needs the viewer")
  if not headless and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    sys.exit("No display found. Use --no-viewer, or run from the desktop session.")
  num_envs = a.runs if headless else 1
  fall_mode = a.fall or ("dnf" if headless else "respawn")
  auto_respawn = a.auto_respawn
  if headless and fall_mode == "respawn" and auto_respawn is None:
    auto_respawn = 1.0
  noise = a.spawn_noise if a.spawn_noise is not None else (0.05 if headless else 0.0)

  env_cfg = make_course_env_cfg(course, num_envs=num_envs, spawn_noise=noise,
                                terminate_on_fall=(fall_mode == "dnf"))
  env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
  env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(k1_course.POLICY_TASK_ID).clip_actions)

  # Policy.
  if a.policy:
    policy, policy_name = load_custom_policy(a.policy, env, a.device), a.policy
  elif a.checkpoint_file:
    policy = load_checkpoint_policy(env, a.checkpoint_file, a.device, a.checkpoint_task)
    policy_name = str(a.checkpoint_file)
  else:
    onnx = a.onnx or DEFAULT_ONNX
    if not Path(onnx).is_file():
      sys.exit(f"ONNX policy not found: {onnx}\n"
               "Put your exported actor there, or pass --onnx / --checkpoint-file / --policy "
               "(see 'Bring your own policy' in README.md).")
    policy, policy_name = OnnxPolicy(onnx, a.device), str(onnx)

  # Referee (scoring).
  mode = "teleop" if a.teleop else ("custom" if a.driver else "auto")
  meta = dict(mode=mode, policy=Path(policy_name).name, L=round(course.L, 3),
              low_hurdle_h=course.low_hurdle_height, high_hurdle_h=course.high_hurdle_height)
  referee = Referee(env, course, RefereeCfg(
    fall_mode=fall_mode, auto_respawn_delay=auto_respawn, max_lap_time=a.max_lap_time,
    stuck_timeout=40.0 if headless else None, one_shot=headless,
  ), csv_path=a.csv, meta=meta, verbose=not a.quiet)

  # Drivers.
  teleop = None
  if a.teleop:
    teleop = Teleop(on_respawn_key=lambda: referee.request_respawn(0))
    teleop.start_window()
    drivers = [teleop]
  elif a.driver:
    make_driver = load_object(a.driver)
    drivers = [make_driver(course, i) for i in range(num_envs)]
  else:
    drivers = [CourseFollower(course, speed_scale=a.speed_scale) for _ in range(num_envs)]

  ctrl = CourseController(env, policy, referee, drivers)
  print(f"[course] L={course.L:.2f} m  low hurdle={course.low_hurdle_height} m  "
        f"high hurdle={course.high_hurdle_height} m  step={course.step_height} m")
  print(f"[course] driver={mode}  policy={policy_name}  envs={num_envs}  fall={fall_mode}  csv={a.csv}")

  if not headless:
    from k1_course.viewer import CourseViewer

    try:
      CourseViewer(env, ctrl, referee).run()
    finally:
      if teleop is not None:
        teleop.alive = False
      referee.finalize()
      print(summarize(referee.results))
    return

  obs = env.get_observations()
  limit_steps = int((a.max_lap_time + 120.0) / env.unwrapped.step_dt)
  tic = time.time()
  with torch.inference_mode():
    for step in range(limit_steps):
      obs, _, _, _ = env.step(ctrl(obs))
      if referee.all_done:
        break
      if step % 1500 == 0 and step:
        print(f"[course] sim {step * env.unwrapped.step_dt:6.0f}s  done {sum(referee.retired)}/{num_envs}  "
              f"wall {time.time() - tic:5.0f}s")
  referee.finalize()
  print("\n=== course summary ===")
  print(summarize(referee.results))


if __name__ == "__main__":
  main()
