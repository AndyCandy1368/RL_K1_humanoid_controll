"""Geometry checks for the mission course (CPU only, no policy).

Run:  python -m pytest -q tests
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

import k1_course  # noqa: F401
from k1_course import CourseCfg, make_course_env_cfg
from k1_course.course_cfg import K1_KNEE_HEIGHT, K1_SHOULDER_WIDTH, RoughProfile
from k1_course.terrain import WALL_BODY
from mjlab.scene import Scene

CFG = CourseCfg()


def _build(c: CourseCfg):
  scene = Scene(make_course_env_cfg(c).scene, device="cpu")
  m = scene.compile()
  d = mujoco.MjData(m)
  origin = scene.env_origins[0].cpu().numpy()
  return scene, m, d, origin


@pytest.fixture(scope="module")
def built():
  scene, m, d, origin = _build(CFG)
  mujoco.mj_forward(m, d)
  return scene, m, d, origin


def _terrain_body(m):
  return m.body("terrain").id


def _wall_body(m):
  return m.body(WALL_BODY).id


def _ray(m, d, origin, p, v, only_terrain=True, body=None):
  """Distance along unit vector v from course point p to the first course geom
  (optionally also checks which body was hit: "ground" or "walls")."""
  geomid = np.zeros(1, np.int32)
  pnt = np.asarray(p, float) + np.array([origin[0], origin[1], 0.0])
  dist = mujoco.mj_ray(m, d, pnt, np.asarray(v, float), None, 1, -1, geomid)
  if only_terrain and geomid[0] >= 0:
    hit = m.geom_bodyid[geomid[0]]
    assert hit in (_terrain_body(m), _wall_body(m))
    if body is not None:
      assert hit == {"ground": _terrain_body(m), "walls": _wall_body(m)}[body], (p, v)
  return dist


def _ground(m, d, origin, x, y):
  return 2.0 - _ray(m, d, origin, (x, y, 2.0), (0, 0, -1))


def test_reference_dimensions():
  # Track = 0.90 (~3x shoulder) + one shoulder width, high hurdle = knee height.
  assert CFG.track_width == pytest.approx(0.90 + K1_SHOULDER_WIDTH, abs=1e-6)
  assert abs(CFG.high_hurdle_height - K1_KNEE_HEIGHT) < 0.02
  assert CFG.L == pytest.approx(28.0 / 3)
  # Mission revision: walls 1.5 m, stairs 0.11 m, low hurdles 0.143 m,
  # soccer corridor 2.3 track widths.
  assert CFG.wall_height == pytest.approx(1.5)
  assert CFG.step_height == pytest.approx(0.11)
  assert CFG.low_hurdle_height == pytest.approx(0.143)
  assert CFG.top_y1 - CFG.top_y0 == pytest.approx(2.3 * CFG.track_width)


def _hfield(m):
  assert m.nhfield == 1
  nrow, ncol = m.hfield_nrow[0], m.hfield_ncol[0]
  adr = m.hfield_adr[0]
  return m.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol) * m.hfield_size[0][2]


def test_rough_heightfield_matches_profile(built):
  _, m, d, o = built
  prof = RoughProfile(CFG)
  H = _hfield(m)
  assert H.shape == prof.H.shape
  assert np.allclose(H, prof.H, atol=1e-5)
  # The section is filled: many rocks, and the ends meet the floor.
  assert len(prof.rocks) >= 100
  assert np.allclose(H[:, 0], 0, atol=1e-6) and np.allclose(H[:, -1], 0, atol=1e-6)
  # Harder than the first revision: taller rocks, steeper banks.
  assert prof.H.max() > 0.06 and CFG.bank_angle_deg == pytest.approx(8.0)
  # Rays hit the heightfield exactly at grid nodes.
  for i, j in ((5, 40), (30, 170), (55, 300)):
    x, y = prof.xs[j], prof.ys[i]
    assert _ground(m, d, o, x, y) == pytest.approx(prof.H[i, j], abs=2e-3)


def test_cross_slope_banks():
  c = CFG
  a, e = c.rough_zones()["banks"]
  mid, T = (a + e) / 2, c.bank_transition
  t = np.tan(np.radians(c.bank_angle_deg))
  left_x = (a + T + mid - T) / 2  # middle of the left-bank hold
  right_x = (mid + T + e - T) / 2
  yl, yr = 0.4, -0.4  # travel is +x: left = +y
  # Left bank: left side lower (robot leans left). Right bank: the opposite.
  slope_l = (c.bank_height(left_x, yr) - c.bank_height(left_x, yl)) / (yl - yr)
  slope_r = (c.bank_height(right_x, yl) - c.bank_height(right_x, yr)) / (yl - yr)
  assert slope_l == pytest.approx(t, rel=1e-6) and slope_r == pytest.approx(t, rel=1e-6)
  # Slope is across the track only: no along-track gradient on the centreline
  # during the holds, and the cross slope never exceeds the bank angle.
  assert c.bank_height(left_x - 0.2, 0.0) == pytest.approx(c.bank_height(left_x + 0.2, 0.0))
  xs = np.linspace(c.rough_x0, c.rough_x1, 2000)
  cross = np.abs(c.bank_height(xs, 0.1) - c.bank_height(xs, -0.1)) / 0.2
  assert cross.max() <= t + 1e-9
  assert c.bank_angle_deg <= 10.0


@pytest.mark.parametrize("side", ["bottom", "right", "top", "left", "stem"])
def test_corridor_width(built, side):
  _, m, d, o = built
  c, z = CFG, 0.85  # above every obstacle, below the walls
  L = c.L
  mid_top = (c.top_y0 + c.top_y1) / 2
  fin_free = [x for x in np.linspace(1.0, L - 1.0, 15) if all(abs(x - f.x) > 0.2 for f in c.fins())]
  samples = {
    "bottom": [((x, 0.0, z), (0, 1, 0)) for x in np.linspace(1.0, L - 1.0, 7)],
    "right": [((L, y, z), (1, 0, 0)) for y in (1.0, CFG.stairs_top_y[0] + 0.5, L - 1.0)],
    "top": [((x, mid_top, z), (0, 1, 0)) for x in fin_free],
    "left": [((0.0, y, z), (1, 0, 0)) for y in np.linspace(1.0, L - 1.0, 7) if abs(y - L) > 0.8],
    "stem": [((0.0, y, z), (1, 0, 0)) for y in (-0.8, -2.6, -4.0)],
  }[side]
  width = c.top_y1 - c.top_y0 if side == "top" else c.track_width
  for p, v in samples:
    a = _ray(m, d, o, p, v, body="walls")
    b = _ray(m, d, o, p, tuple(-np.array(v)), body="walls")
    assert a + b == pytest.approx(width, abs=1e-3), (side, p, a, b)


def test_walls_height(built):
  _, m, d, o = built
  c = CFG
  w, t = c.half_w, c.wall_thickness
  tops = [(c.L / 2, -w - t / 2), (c.L + w + t / 2, c.L / 2), (c.L / 2, c.L / 2),  # south, east, block
          (c.L / 2, c.top_y1 + t / 2), (-w - t / 2, c.L / 2)]  # north, west
  for x, y in tops:
    assert _ground(m, d, o, x, y) == pytest.approx(c.wall_height, abs=1e-3), (x, y)


def test_zigzag_fins(built):
  _, m, d, o = built
  c, z = CFG, 0.85
  fins = c.fins()
  assert len(fins) == 4
  assert [f.side for f in fins] == ["north", "south", "north", "south"]  # right, left, right, left
  assert all(a.x > b.x for a, b in zip(fins, fins[1:]))  # driving order is -x
  for f in fins:
    # At the fin, the free gap is one track width, centred on gap_y.
    up = _ray(m, d, o, (f.x, f.gap_y, z), (0, 1, 0), body="walls")
    down = _ray(m, d, o, (f.x, f.gap_y, z), (0, -1, 0), body="walls")
    assert up + down == pytest.approx(c.track_width, abs=1e-3)
    assert up == pytest.approx(down, abs=1e-3)
    assert _ground(m, d, o, f.x, (f.y0 + f.y1) / 2) == pytest.approx(c.wall_height, abs=1e-3)
  # The ball sits west of the last fin.
  assert c.ball_x < min(f.x for f in fins) - 1.0


def test_stairs_profile(built):
  _, m, d, o = built
  c = CFG
  ys = np.arange(c.stairs_y0 - 0.5, c.stairs_y1 + 0.5, 0.01)
  h = np.array([_ground(m, d, o, c.L, y) for y in ys])
  rises = np.diff(h)
  ups = rises[rises > 0.01]
  downs = rises[rises < -0.01]
  assert len(ups) == c.num_steps and len(downs) == c.num_steps
  assert np.allclose(ups, c.step_height, atol=1e-3)
  assert np.allclose(downs, -c.step_height, atol=1e-3)
  assert h.max() == pytest.approx(c.num_steps * c.step_height, abs=1e-3)
  # Tread depth: distance between consecutive up-rises.
  up_y = ys[1:][rises > 0.01]
  assert np.allclose(np.diff(up_y), c.step_tread, atol=0.011)
  # Stairs fill the whole corridor width.
  for dx in (-c.half_w + 0.01, c.half_w - 0.01):
    assert _ground(m, d, o, c.L + dx, c.stairs_top_y[0] + 0.5) == pytest.approx(h.max(), abs=1e-3)


def test_hurdles(built):
  _, m, d, o = built
  c = CFG
  for y in c.low_hurdles:
    _ray(m, d, o, (0.0, y, 2.0), (0, 0, -1), body="ground")  # hurdles never count as walls
    assert _ground(m, d, o, 0.0, y) == pytest.approx(c.low_hurdle_height, abs=1e-3)
  assert len(c.low_hurdles) == 3
  assert _ground(m, d, o, 0.0, c.high_hurdle_y) == pytest.approx(c.high_hurdle_height, abs=1e-3)


def test_hurdles_can_be_disabled():
  c = replace(CFG, low_hurdle_height=0.0, high_hurdle_height=0.0)
  _, m, d, o = _build(c)
  mujoco.mj_forward(m, d)
  for y in c.low_hurdle_positions + (c.high_hurdle_y,):
    assert _ground(m, d, o, 0.0, y) == pytest.approx(0.0, abs=1e-3)


def test_goal_mouth(built):
  _, m, d, o = built
  c = CFG
  z = 0.5 * c.goal_height
  gx, y_post = c.goal_centre_x, c.top_y1 + c.wall_thickness / 2
  assert gx == pytest.approx(c.ball_x)  # goal is in line with the ball
  left = _ray(m, d, o, (gx, y_post, z), (-1, 0, 0))
  right = _ray(m, d, o, (gx, y_post, z), (1, 0, 0))
  assert left + right == pytest.approx(c.goal_width, abs=1e-3)
  # Clear height under the crossbar.
  assert _ray(m, d, o, (gx, y_post, 0.01), (0, 0, 1)) + 0.01 == pytest.approx(c.goal_height, abs=1e-3)
  # A ball rolling north from its start spot reaches the back of the net.
  by = c.ball_pos[1]
  assert by == pytest.approx((c.top_y0 + c.top_y1) / 2)  # ball on the corridor centreline
  back = _ray(m, d, o, (gx, by, c.ball_radius), (0, 1, 0))
  assert back == pytest.approx(c.top_y1 + c.goal_depth - by, abs=1e-3)
  # Scoring rule.
  assert c.ball_scored(gx, c.top_y1 + c.ball_radius + 0.01)
  assert not c.ball_scored(gx, c.top_y1)
  assert not c.ball_scored(gx + c.goal_width / 2 + 0.05, c.top_y1 + 0.3)


def test_respawn_point():
  c = CFG
  # Inside a wall -> back in the corridor, 0.3 m clear of the wall.
  x, y = c.respawn_point(c.L / 2, -c.half_w - 0.05)
  assert y == pytest.approx(-c.half_w + 0.3) and x == pytest.approx(c.L / 2)
  # Lying across a fin -> on its approach (east) side.
  f = c.fins()[0]
  x, y = c.respawn_point(f.x - 0.05, (f.y0 + f.y1) / 2)
  assert x > f.x + c.fin_thickness / 2
  # Lying on a low hurdle -> on its approach (north) side.
  h = c.low_hurdles[0]
  x, y = c.respawn_point(0.0, h)
  assert y > h + c.hurdle_thickness / 2
  # A free spot stays where it is.
  assert c.respawn_point(3.0, 0.0) == pytest.approx((3.0, 0.0))


def test_bottom_left_cell_open_to_stem_and_track(built):
  _, m, d, o = built
  c = CFG
  z = 0.85
  assert _ray(m, d, o, (0.0, 0.0, z), (0, -1, 0)) < 0  # stem and its south end are open (no hit)
  assert _ray(m, d, o, (0.0, 0.0, z), (1, 0, 0)) > c.L  # bottom side, no central block in the way
  assert _ray(m, d, o, (0.0, 0.0, z), (-1, 0, 0), body="walls") == pytest.approx(c.half_w, abs=1e-3)


def test_spawn_is_clear(built):
  scene, m, d, o = built
  robot = scene.entities["robot"]
  ball = scene.entities["ball"]
  init = robot.cfg.init_state
  d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
  adr = m.jnt_qposadr[m.joint("robot/floating_base_joint").id] if _has_joint(m, "robot/floating_base_joint") else _free_adr(m, "robot/")
  d.qpos[adr:adr + 3] = o + np.array(init.pos)
  d.qpos[adr + 3:adr + 7] = init.rot
  badr = _free_adr(m, "ball/")
  d.qpos[badr:badr + 3] = o + np.array(CFG.ball_pos)
  d.qpos[badr + 3:badr + 7] = (1, 0, 0, 0)
  mujoco.mj_forward(m, d)
  course_bodies = (_terrain_body(m), _wall_body(m))
  robot_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("robot/")
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]
  course_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in course_bodies and g != _floor_geom(m)
                  and (m.geom_contype[g] or m.geom_conaffinity[g])]
  # No contact with anything but the floor ...
  touching = [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]
              if {c.geom1, c.geom2} & set(course_geoms)]
  assert not touching, touching
  # ... and nothing within 10 cm. (Keep distmax small: mj_geomDistance on
  # meshes returns bogus 0.0 for large distmax.)
  clear = 0.10
  fromto = np.zeros(6)
  closest = min(mujoco.mj_geomDistance(m, d, a, b, clear, fromto) for a in robot_geoms for b in course_geoms)
  assert closest >= clear - 1e-9, f"robot spawn is {closest:.3f} m from a course geom"
  # The ball spawn does not overlap anything either.
  bg = m.geom("ball/ball_geom").id
  assert min(mujoco.mj_geomDistance(m, d, bg, b, clear, fromto) for b in course_geoms) > 0.0
  # Spawn lies before the timing start line.
  assert init.pos[0] < CFG.start_line_x


def _has_joint(m, name):
  try:
    m.joint(name)
    return True
  except KeyError:
    return False


def _free_adr(m, prefix):
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name.startswith(prefix):
      return m.jnt_qposadr[j]
  raise KeyError(prefix)


def _floor_geom(m):
  tb = _terrain_body(m)
  geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
  return max(geoms, key=lambda g: m.geom_size[g][0] * m.geom_size[g][1])
