"""Record one lap and save the four lap sections side by side as a GIF.

  python scripts/record_video.py                          # reference driver, default policy
  python scripts/record_video.py --onnx my.onnx --out my_run.gif
  python scripts/record_video.py --policy my_policy.py:make_policy

Rendering is offscreen (no window). Each panel follows the robot through one
section (rough, stairs, soccer, low hurdles); every panel is time-lapsed to the
same length, and its speed-up is printed in the corner.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

import k1_course
from k1_course import (
  DEFAULT_ONNX, CourseCfg, CourseController, CourseFollower, OnnxPolicy, Referee, RefereeCfg,
  load_checkpoint_policy, load_custom_policy, make_course_env_cfg,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

SECTIONS = ("1 Rough terrain", "2 Stairs", "3 Zig-zag + goal", "4 Low hurdles")
# Chase camera per section: (azimuth, elevation, distance).
CAMERAS = ((0, -25, 3.0), (90, -25, 3.0), (165, -45, 4.2), (-90, -28, 3.2))


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--onnx", type=Path, default=None)
  p.add_argument("--checkpoint-file", type=Path, default=None)
  p.add_argument("--policy", default=None, help="'module:fn' or 'file.py:fn', fn(env, device)")
  p.add_argument("--out", type=Path, default=Path("docs/course_run.gif"))
  p.add_argument("--panel", type=int, nargs=2, default=(320, 240), metavar=("W", "H"))
  p.add_argument("--frames", type=int, default=72, help="frames per panel")
  p.add_argument("--fps", type=int, default=12)
  p.add_argument("--attempts", type=int, default=5, help="retries until a clean lap (goal scored)")
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()

  c = CourseCfg()
  env = ManagerBasedRlEnv(cfg=make_course_env_cfg(c, num_envs=1, spawn_noise=0.03), device=a.device)
  env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(k1_course.POLICY_TASK_ID).clip_actions)
  if a.policy:
    policy = load_custom_policy(a.policy, env, a.device)
  elif a.checkpoint_file:
    policy = load_checkpoint_policy(env, a.checkpoint_file, a.device)
  else:
    onnx = a.onnx or DEFAULT_ONNX
    if not Path(onnx).is_file():
      sys.exit(f"ONNX policy not found: {onnx}")
    policy = OnnxPolicy(onnx, a.device)

  m = env.unwrapped.sim.mj_model
  d = mujoco.MjData(m)
  w, h = a.panel
  m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
  renderer = mujoco.Renderer(m, h, w)

  for attempt in range(a.attempts):
    torch.manual_seed(attempt)
    clips, dur, ok = record_lap(env, policy, c, d, renderer)
    print(f"[record] attempt {attempt + 1}: lap {'finished' if ok else 'not finished'}, "
          f"section times {[round(t, 1) for t in dur]}")
    if ok:
      break
  else:
    print("[record] no clean lap; saving the last attempt")

  panels = []
  for k, frames in enumerate(clips):
    idx = np.linspace(0, len(frames) - 1, a.frames).round().astype(int) if frames else []
    speed = dur[k] / (a.frames / a.fps) if frames else 0.0
    panel = [label(frames[i], f"{SECTIONS[k]}  x{speed:.0f}") for i in idx] if frames else \
      [Image.new("RGB", (w, h))] * a.frames
    panels.append(panel)
  out = []
  for f in range(a.frames):
    img = Image.new("RGB", (w * 4, h))
    for k in range(4):
      img.paste(panels[k][f], (k * w, 0))
    out.append(img)
  a.out.parent.mkdir(parents=True, exist_ok=True)
  out[0].save(a.out, save_all=True, append_images=out[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
  print(f"[record] {a.out}  ({a.out.stat().st_size / 1e6:.1f} MB)")


def record_lap(env, policy, c, d, renderer, sample_every: int = 2):
  """Run one lap; return per-section frames, section durations, finished flag."""
  referee = Referee(env, c, RefereeCfg(fall_mode="respawn", auto_respawn_delay=1.0), verbose=False)
  ctrl = CourseController(env, policy, referee, [CourseFollower(c)])
  env.reset()
  obs = env.get_observations()
  u = env.unwrapped
  clips: list[list[np.ndarray]] = [[], [], [], []]
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  m = u.sim.mj_model
  with torch.inference_mode():
    for step in range(int(300 / u.step_dt)):
      obs, *_ = env.step(ctrl(obs))
      tm = referee.timers[0]
      if tm.status in ("finished", "bonus", "dnf"):
        break
      if step % sample_every:
        continue
      k = min(tm.checkpoints, 3)
      d.qpos[:] = u.sim.data.qpos[0].cpu().numpy()
      mujoco.mj_forward(m, d)
      root = u.scene["robot"].data.root_link_pos_w[0].cpu().numpy()
      cam.azimuth, cam.elevation, cam.distance = CAMERAS[k]
      cam.lookat[:] = root + np.array([0.0, 0.0, -0.2])
      renderer.update_scene(d, cam)
      clips[k].append(renderer.render().copy())
  tm = referee.timers[0]
  marks = [0.0, *tm.cp_times[:3], tm.lap_time]
  dur = [(b - a) if a is not None and b is not None else len(clips[i]) * sample_every * u.step_dt
         for i, (a, b) in enumerate(zip(marks[:-1], marks[1:]))]
  return clips, dur, tm.status in ("finished", "bonus") and tm.goal_scored


def label(frame: np.ndarray, text: str) -> Image.Image:
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img)
  draw.rectangle((0, 0, 8 + 7 * len(text), 18), fill=(0, 0, 0))
  draw.text((4, 3), text, fill=(255, 255, 255))
  return img


if __name__ == "__main__":
  main()
