"""Measure K1 Rev.1 reference dimensions used by the course spec.

  python scripts/measure_robot.py

Shoulder width = distance between the L/R shoulder roll joint centres;
knee height = knee joint centre above the sole, in the default standing pose.
"""

import re

import mujoco
import numpy as np

from mjlab.entity import Entity
from source.assets.robots import K1_REV1_CFG as CFG


def standing_model():
  m = Entity(CFG).spec.compile()
  d = mujoco.MjData(m)
  for pattern, value in CFG.init_state.joint_pos.items():
    for j in range(m.njnt):
      if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE and re.fullmatch(pattern, m.joint(j).name):
        d.qpos[m.jnt_qposadr[j]] = value
  d.qpos[:3] = (0.0, 0.0, 0.78)
  d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  mujoco.mj_forward(m, d)
  return m, d


def geom_points(m, d, g):
  """World-frame vertices (meshes) or box corners (primitives) of geom g."""
  if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    v = m.mesh_vert[a:a + n]
  else:
    s = m.geom_size[g]
    v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
  return d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T


def extent(m, d, body_filter):
  pts = [geom_points(m, d, g) for g in range(m.ngeom) if body_filter(m.body(m.geom_bodyid[g]).name)]
  p = np.concatenate(pts)
  return p.min(0), p.max(0)


def main():
  m, d = standing_model()
  anchor = lambda name: d.xanchor[m.joint(name).id]  # noqa: E731

  shoulder = np.linalg.norm(anchor("left_shoulder_roll_joint") - anchor("right_shoulder_roll_joint"))
  sole_z = extent(m, d, lambda b: "ankle_roll" in b)[0][2]
  knee = anchor("left_knee_joint")[2] - sole_z
  lo, hi = extent(m, d, lambda b: True)

  print(f"shoulder width (roll joints) {shoulder:.3f} m")
  print(f"knee joint above sole        {knee:.3f} m")
  print(f"overall size x {hi[0] - lo[0]:.3f}  y {hi[1] - lo[1]:.3f}  height {hi[2] - sole_z:.3f} m")


if __name__ == "__main__":
  main()
