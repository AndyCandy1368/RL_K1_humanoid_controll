"""Render images of the course to PNG: two overviews and one close-up per
section (used by the README).

  python scripts/render_course.py   # -> docs/course_*.png, docs/section_*.png
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

import k1_course  # noqa: F401
from k1_course import CourseCfg, make_course_env_cfg
from mjlab.envs import ManagerBasedRlEnv


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--out", type=Path, default=Path("docs/course"))
  p.add_argument("--L", type=float, default=None)
  p.add_argument("--width", type=int, default=1400)
  p.add_argument("--height", type=int, default=1400)
  a = p.parse_args()
  c = CourseCfg() if a.L is None else CourseCfg(L=a.L)
  env = ManagerBasedRlEnv(cfg=make_course_env_cfg(c), device="cuda:0" if torch.cuda.is_available() else "cpu")
  env.reset()
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
  mujoco.mj_forward(m, d)
  origin = env.scene.env_origins[0].cpu().numpy()
  xmin, xmax, ymin, ymax = c.bounds()
  centre = origin + np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 0.0])
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width)
  m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
  r = mujoco.Renderer(m, a.height, a.width)
  a.out.parent.mkdir(parents=True, exist_ok=True)
  views = {
    "top": dict(elevation=-90, azimuth=90, distance=max(xmax - xmin, ymax - ymin) * 1.55, lookat=centre),
    "persp": dict(elevation=-50, azimuth=-60, distance=max(xmax - xmin, ymax - ymin) * 1.7, lookat=centre),
  }
  for name, v in views.items():
    path = a.out.with_name(f"{a.out.name}_{name}.png")
    shoot(r, d, v, path)

  # Close-ups: (lookat in course coordinates, azimuth, elevation, distance).
  L, bx, by = c.L, c.ball_pos[0], c.ball_pos[1]
  mid_rough = (c.rough_x0 + c.rough_x1) / 2
  sections = {
    "1_rough": ((mid_rough - 0.5, 0.0, 0.0), 0, -30, 5.0),
    "2_stairs": ((L, c.stairs_y0 + 1.5, 0.3), 85, -25, 3.8),
    "3_zigzag": (((c.fins()[0].x + c.fins()[-1].x) / 2, (c.top_y0 + c.top_y1) / 2, 0.0), 110, -55, 7.5),
    "3_goal": ((bx, by + 0.4, 0.1), 140, -32, 3.6),
    "4_hurdles": ((0.0, c.low_hurdle_positions[1], 0.0), -90, -32, 5.5),
    "5_bonus": ((0.0, (c.lap_end_y + c.bonus_finish_y) / 2, 0.1), -90, -40, 4.0),
  }
  rs = mujoco.Renderer(m, 800, 1200)
  for name, (look, az, el, dist) in sections.items():
    v = dict(lookat=origin + np.array(look), azimuth=az, elevation=el, distance=dist)
    shoot(rs, d, v, a.out.parent / f"section_{name}.png")


def shoot(r, d, v, path):
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.elevation, cam.azimuth, cam.distance = v["elevation"], v["azimuth"], v["distance"]
  cam.lookat[:] = v["lookat"]
  r.update_scene(d, cam)
  Image.fromarray(r.render()).save(path)
  print(f"[render] {path}")


if __name__ == "__main__":
  main()
