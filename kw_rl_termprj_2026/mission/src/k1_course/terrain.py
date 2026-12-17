"""The mission-race course as a single mjlab sub-terrain.

[OPEN] Map file. You may read and change it, e.g. to build your own training
terrains. Official evaluation always uses the default ``CourseCfg()``.

Ground-like geoms (floor, rough heightfield, stairs, hurdles) live in the
generator's ``terrain`` body, so the feet contact sensor (secondary body
"terrain") works unchanged. Walls, the central block, the zig-zag fins and the
goal frame live in the child body ``WALL_BODY``; the referee counts robot
contacts with that body as wall hits.
Collision geometry is boxes/capsules only; marker lines are visual-only
(contype = conaffinity = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

from .course_cfg import CourseCfg, RoughProfile

WALL_BODY = "course_walls"

_BOX = mujoco.mjtGeom.mjGEOM_BOX
_CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE

FLOOR = (0.40, 0.43, 0.46, 1.0)
WALL = (0.86, 0.85, 0.80)
BLOCK = (0.93, 0.91, 0.86)
ROCK_LO = np.array([0.66, 0.56, 0.42])  # low ground
ROCK_HI = np.array([0.30, 0.22, 0.15])  # rock tops / high bank edge
STAIR_LO = np.array([0.98, 0.86, 0.66])
STAIR_HI = np.array([0.85, 0.55, 0.25])
LOW_HURDLE = (0.95, 0.75, 0.20, 1.0)
HIGH_HURDLE = (0.90, 0.30, 0.20, 1.0)
GOAL_POST = (0.97, 0.97, 0.97, 1.0)
GOAL_NET = (0.90, 0.95, 0.92, 0.35)
LINE_START = (0.10, 0.70, 0.45, 1.0)
LINE_BONUS = (0.95, 0.75, 0.10, 1.0)


def course_origin_offset(c: CourseCfg) -> tuple[float, float]:
  """Offset from course coordinates to the sub-terrain's local frame."""
  xmin, _, ymin, _ = c.bounds()
  return (c.floor_margin - xmin, c.floor_margin - ymin)


def course_patch_size(c: CourseCfg) -> tuple[float, float]:
  xmin, xmax, ymin, ymax = c.bounds()
  return (xmax - xmin + 2 * c.floor_margin, ymax - ymin + 2 * c.floor_margin)


class _Builder:
  """Adds geoms in course coordinates to the ground body or the wall body."""

  def __init__(self, body: mujoco.MjsBody, offset: tuple[float, float]):
    self.body = body
    self.walls = body.add_body(name=WALL_BODY)
    self.ox, self.oy = offset
    self.geoms: list[TerrainGeometry] = []

  def box(self, x0, x1, y0, y1, z0, z1, rgba, visual_only=False, wall=False):
    pos = ((x0 + x1) / 2 + self.ox, (y0 + y1) / 2 + self.oy, (z0 + z1) / 2)
    size = (abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2)
    return self._add(_BOX, size, pos, rgba, visual_only, None, wall)

  def capsule(self, centre, radius, half_len, rgba, quat=None, wall=False):
    pos = (centre[0] + self.ox, centre[1] + self.oy, centre[2])
    return self._add(_CAPSULE, (radius, half_len, 0.0), pos, rgba, False, quat, wall)

  def _add(self, gtype, size, pos, rgba, visual_only, quat, wall):
    kw = dict(type=gtype, size=size, pos=pos, rgba=rgba)
    if quat is not None:
      kw["quat"] = quat
    if visual_only:
      kw.update(contype=0, conaffinity=0)
    body = self.walls if wall else self.body
    g = body.add_geom(**kw)
    if wall:
      g.name = f"{WALL_BODY}_{len(self.walls.geoms) - 1}"
    self.geoms.append(TerrainGeometry(geom=g, color=tuple(rgba)))
    return g


@dataclass(kw_only=True)
class CourseTerrainCfg(SubTerrainCfg):
  course: CourseCfg = field(default_factory=CourseCfg)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng  # The course is fixed; rocks use course.seed.
    c = self.course
    b = _Builder(spec.body("terrain"), course_origin_offset(c))
    sx, sy = self.size
    w, t, H = c.half_w, c.wall_thickness, c.wall_height
    L = c.L
    wall_rgba = (*WALL, c.wall_alpha)
    block = (*BLOCK, c.wall_alpha)

    # Floor: one slab whose top is z = 0 across the whole patch.
    b.box(-b.ox, sx - b.ox, -b.oy, sy - b.oy, -1.0, 0.0, FLOOR)

    # Central block and outer walls. The north wall sits on the far side of
    # the widened soccer corridor and holds the goal.
    Y1 = c.top_y1
    b.box(w, L - w, w, L - w, 0.0, H, block, wall=True)
    b.box(w, L + w + t, -w - t, -w, 0.0, H, wall_rgba, wall=True)  # south (bottom side)
    b.box(L + w, L + w + t, -w - t, Y1 + t, 0.0, H, wall_rgba, wall=True)  # east
    b.box(-w - t, -w, -c.stem_length, Y1 + t, 0.0, H, wall_rgba, wall=True)  # west + stem west
    b.box(w, w + t, -c.stem_length, -w, 0.0, H, wall_rgba, wall=True)  # stem east
    gx = c.goal_centre_x
    gap = c.goal_width / 2 + 2 * c.goal_post_radius
    b.box(-w - t, gx - gap, Y1, Y1 + t, 0.0, H, wall_rgba, wall=True)  # north, west of goal
    b.box(gx + gap, L + w + t, Y1, Y1 + t, 0.0, H, wall_rgba, wall=True)  # north, east of goal
    for f in c.fins():
      ft = c.fin_thickness / 2
      b.box(f.x - ft, f.x + ft, f.y0, f.y1, 0.0, H, wall_rgba, wall=True)

    self._rough(b, c, spec)
    self._stairs(b, c)
    self._goal(b, c, wall_rgba)
    self._hurdles(b, c)
    self._lines(b, c)

    origin = np.array([b.ox, b.oy, 0.0])
    return TerrainOutput(origin=origin, geometries=b.geoms)

  # 1. rough terrain: one heightfield (rocks + left/right cross-slope banks) ---
  @staticmethod
  def _rough(b: _Builder, c: CourseCfg, spec: mujoco.MjSpec) -> None:
    prof = RoughProfile(c)
    H = prof.H
    zmax = max(float(H.max()), 1e-3)
    base = 0.05
    field = spec.add_hfield(
      name="course_rough",
      size=[(prof.x1 - prof.x0) / 2, c.half_w, zmax, base],
      nrow=prof.ny,
      ncol=prof.nx,
      userdata=(H / zmax).flatten().astype(np.float32).tolist(),
    )
    # Earth-coloured texture shaded by height (rows = y, cols = x).
    u = (H / zmax)[..., None]
    rgb = (ROCK_LO * (1 - u) + ROCK_HI * u) * 255
    tex = spec.add_texture(name="course_rough_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           width=prof.nx, height=prof.ny)
    tex.data = np.flipud(rgb.astype(np.uint8)).tobytes()
    mat = spec.add_material(name="course_rough_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "course_rough_tex"
    geom = b.body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=((prof.x0 + prof.x1) / 2 + b.ox, b.oy, 0.0),
      material="course_rough_mat",
    )
    # color=None: keep the texture instead of the generator's height colour.
    b.geoms.append(TerrainGeometry(geom=geom, hfield=field, color=None))

  # 2. stairs -------------------------------------------------------------------
  @staticmethod
  def _stairs(b: _Builder, c: CourseCfg) -> None:
    w, L = c.half_w, c.L
    top = c.num_steps * c.step_height
    for y0, y1, z in c.stair_treads():
      rgb = STAIR_LO + (STAIR_HI - STAIR_LO) * (z / top)
      b.box(L - w, L + w, y0, y1, 0.0, z, (*rgb, 1.0))

  # 3. goal: in the north wall, opening to the south ------------------------------
  @staticmethod
  def _goal(b: _Builder, c: CourseCfg, wall_rgba) -> None:
    t, Y1, gx = c.wall_thickness, c.top_y1, c.goal_centre_x
    r, gw, gh, depth = c.goal_post_radius, c.goal_width, c.goal_height, c.goal_depth
    post_y = Y1 + t / 2
    for s in (-1, 1):  # posts: clear opening between inner surfaces = goal_width
      b.capsule((gx + s * (gw / 2 + r), post_y, gh / 2 + r / 2), r, gh / 2 + r / 2, GOAL_POST, wall=True)
    xbar_quat = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)  # z -> x
    b.capsule((gx, post_y, gh + r), r, gw / 2 + r, GOAL_POST, quat=xbar_quat, wall=True)
    # Wall above the goal mouth.
    gap = gw / 2 + 2 * r
    b.box(gx - gap, gx + gap, Y1, Y1 + t, gh + 2 * r, c.wall_height, wall_rgba, wall=True)
    # Net box behind the mouth: sides, back, roof.
    yb = Y1 + depth
    nt = 0.02
    for s in (-1, 1):
      x_in = gx + s * gap
      b.box(x_in, x_in + s * nt, Y1 + t, yb, 0.0, gh + 2 * r, GOAL_NET, wall=True)
    b.box(gx - gap - nt, gx + gap + nt, yb, yb + nt, 0.0, gh + 2 * r, GOAL_NET, wall=True)
    b.box(gx - gap - nt, gx + gap + nt, Y1 + t, yb + nt, gh + 2 * r, gh + 2 * r + nt, GOAL_NET, wall=True)

  # 4/5. hurdles -----------------------------------------------------------------
  @staticmethod
  def _hurdles(b: _Builder, c: CourseCfg) -> None:
    w, ht = c.half_w, c.hurdle_thickness
    for y in c.low_hurdles:
      b.box(-w, w, y - ht / 2, y + ht / 2, 0.0, c.low_hurdle_height, LOW_HURDLE)
    if c.high_hurdle_height > 0:
      y = c.high_hurdle_y
      b.box(-w, w, y - ht / 2, y + ht / 2, 0.0, c.high_hurdle_height, HIGH_HURDLE)

  # marker lines (visual only) ---------------------------------------------------
  @staticmethod
  def _lines(b: _Builder, c: CourseCfg) -> None:
    w, lw, z = c.half_w, 0.05, 0.002
    x = c.start_line_x
    b.box(x - lw / 2, x + lw / 2, -w, w, 0.0, z, LINE_START, visual_only=True)
    y = c.lap_end_y
    b.box(-w, w, y - lw / 2, y + lw / 2, 0.0, z, LINE_START, visual_only=True)
    y = c.bonus_finish_y
    b.box(-w, w, y - lw / 2, y + lw / 2, 0.0, z, LINE_BONUS, visual_only=True)


def course_terrain_generator_cfg(c: CourseCfg) -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    seed=c.seed,
    curriculum=False,
    size=course_patch_size(c),
    border_width=c.border_width,
    num_rows=1,
    num_cols=1,
    color_scheme="height",
    sub_terrains={"course": CourseTerrainCfg(course=c)},
  )
