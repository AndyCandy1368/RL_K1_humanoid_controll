"""Reference driver: a scripted waypoint follower for the whole course.

[OPEN] This is only a baseline that shows how a driver works. Replace it,
change it, or write your own driver (see ``controller.Driver``).

The route is a list of tasks run in order. Each task returns a command
(vx, vy, wz) from ``command(state)``, or None when it is finished:
  PathTask  pure pursuit along a rounded polyline
  PoseTask  go to a pose with forward/sideways/turn commands (ball line-up)
  PushTask  walk straight with a fixed heading (pushes the ball)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from k1_course.controller import CourseState
from k1_course.course_cfg import CourseCfg

VX_MAX, VY_MAX, WZ_MAX = 1.5, 0.5, 1.0  # command ranges the pretrained policy was trained on


@dataclass
class Leg:
  """Polyline leg ending at (x, y)."""

  x: float
  y: float
  speed: float = 0.8
  radius: float = 0.3
  """Corner rounding at the end point."""
  lookahead: float = 0.55


def _rounded_polyline(start, legs: list[Leg], ds: float) -> tuple[np.ndarray, np.ndarray]:
  """Dense samples of a polyline with rounded corners, plus each sample's leg."""
  pts = np.array([start] + [(lg.x, lg.y) for lg in legs], dtype=float)
  out, lab = [pts[0]], [0]
  for i in range(1, len(pts) - 1):
    p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
    d0 = (p1 - p0) / np.linalg.norm(p1 - p0)
    d1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    turn = math.atan2(d0[0] * d1[1] - d0[1] * d1[0], float(d0 @ d1))
    radius = legs[i - 1].radius
    if abs(turn) < 1e-6 or radius <= 0:
      out.append(p1)
      lab.append(i - 1)
      continue
    tlen = radius * math.tan(abs(turn) / 2)
    a, b = p1 - d0 * tlen, p1 + d1 * tlen
    out.append(a)
    lab.append(i - 1)
    normal = np.array([-d0[1], d0[0]]) * math.copysign(1.0, turn)
    centre = a + normal * radius
    a0 = math.atan2(a[1] - centre[1], a[0] - centre[0])
    n = max(2, int(abs(turn) * radius / ds))
    for k in range(1, n):
      ang = a0 + turn * k / n
      out.append(centre + radius * np.array([math.cos(ang), math.sin(ang)]))
      lab.append(i)
    out.append(b)
    lab.append(i)
  out.append(pts[-1])
  lab.append(len(legs) - 1)
  out = np.array(out)
  seg = np.linalg.norm(np.diff(out, axis=0), axis=1)
  s = np.concatenate([[0.0], np.cumsum(seg)])
  s_new = np.arange(0.0, s[-1], ds)
  path = np.stack([np.interp(s_new, s, out[:, 0]), np.interp(s_new, s, out[:, 1])], 1)
  idx = np.clip(np.searchsorted(s, s_new, side="right") - 1, 0, len(lab) - 1)
  return path, np.array(lab)[idx]


class PathTask:
  def __init__(self, c: CourseCfg, start, legs: list[Leg], speed_scale: float = 1.0, ds: float = 0.05):
    self.c, self.ds = c, ds
    self.path, leg_of = _rounded_polyline(start, legs, ds)
    self.lookahead = np.array([legs[k].lookahead for k in leg_of])
    leg_speed = np.array([legs[k].speed for k in leg_of])
    zone = np.array([self._zone_speed(p) for p in self.path])
    self.speeds = np.minimum(leg_speed, zone) * speed_scale
    self.idx = 0
    self.back_search = 5

  def _zone_speed(self, p) -> float:
    """Slow zones: rough 0.4, stairs 0.3, hurdles 0.3 m/s."""
    c, w = self.c, self.c.half_w
    x, y = float(p[0]), float(p[1])
    if abs(y) <= w and c.rough_x0 - 0.5 <= x <= c.rough_x1 + 0.3:
      return 0.5
    if abs(x - c.L) <= w and c.stairs_y0 - 0.6 <= y <= c.stairs_y1 + 0.3:
      return 0.4
    if abs(x) <= w:
      hurdles = list(c.low_hurdle_positions) + [c.high_hurdle_y]
      if any(abs(y - h) < 0.8 for h in hurdles):
        return 0.3
    return 1.5

  def reset(self) -> None:
    self.idx = 0

  def relocalize(self) -> None:
    self.back_search = 40  # one wide search after a respawn

  def command(self, s: CourseState):
    x, y, yaw = s.x, s.y, s.yaw
    pos = np.array([x, y])
    lo, hi = max(self.idx - self.back_search, 0), min(self.idx + 60, len(self.path))
    self.back_search = 5
    d = np.linalg.norm(self.path[lo:hi] - pos, axis=1)
    self.idx = lo + int(np.argmin(d))
    if self.idx >= len(self.path) - 2:
      return None  # done
    tgt = self.path[min(self.idx + int(self.lookahead[self.idx] / self.ds), len(self.path) - 1)]
    dx, dy = tgt - pos
    c_, s_ = math.cos(yaw), math.sin(yaw)
    bx, by = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
    alpha = math.atan2(by, bx)
    ld = max(math.hypot(bx, by), 1e-3)
    v = float(self.speeds[self.idx: self.idx + int(0.6 / self.ds) + 1].min())
    wz = v * 2.0 * math.sin(alpha) / ld
    if abs(alpha) > 1.0:  # badly off heading: turn mostly in place
      v, wz = 0.05, math.copysign(WZ_MAX, alpha)
    if abs(wz) > WZ_MAX:
      v *= WZ_MAX / abs(wz)
      wz = math.copysign(WZ_MAX, wz)
    return float(np.clip(v, 0.0, VX_MAX)), 0.0, float(wz)


class PoseTask:
  """Go to (x, y) and face ``yaw`` using forward, sideways and turn commands."""

  def __init__(self, x: float, y: float, yaw: float, tol: float = 0.06, yaw_tol: float = 0.08,
               v_max: float = 0.3, v_min: float = 0.12, timeout: float = 8.0, x_from_ball: bool = False):
    self.target = np.array([x, y])
    self.x_from_ball = x_from_ball  # follow the ball's current x (it may have been nudged)
    self.yaw, self.tol, self.yaw_tol, self.timeout = yaw, tol, yaw_tol, timeout
    self.v_max, self.v_min = v_max, v_min  # v_min: the policy ignores tiny commands
    self.t0: float | None = None

  def reset(self) -> None:
    self.t0 = None

  def relocalize(self) -> None:
    pass

  def command(self, s: CourseState):
    x, y, yaw, t = s.x, s.y, s.yaw, s.t
    if self.t0 is None:
      self.t0 = t
    if self.x_from_ball:
      self.target[0] = s.ball_x
    dx, dy = self.target - np.array([x, y])
    c_, s_ = math.cos(yaw), math.sin(yaw)
    ex, ey = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
    eyaw = math.atan2(math.sin(self.yaw - yaw), math.cos(self.yaw - yaw))
    # Done when beside/behind the target (the robot cannot step backward).
    if (ex < self.tol and abs(ey) < self.tol and abs(eyaw) < self.yaw_tol) or t - self.t0 > self.timeout:
      return None
    wz = float(np.clip(2.0 * eyaw, -WZ_MAX, WZ_MAX))
    if abs(eyaw) > 0.3:  # turn first, then translate
      return 0.0, 0.0, wz
    vx = float(np.clip(1.5 * ex, 0.0, self.v_max)) if ex > self.tol else 0.0
    vy = float(np.clip(1.5 * ey, -self.v_max, self.v_max)) if abs(ey) > self.tol else 0.0
    if vy:
      vy = math.copysign(max(abs(vy), self.v_min), vy)
    if vx:
      vx = max(vx, self.v_min)
    return vx, vy, wz


class PushTask:
  """Push the ball at a target: aim once from the ball's position when the
  task starts, then walk straight along that line with a fixed heading until
  the robot reaches ``y_end``."""

  def __init__(self, target: tuple[float, float], y_end: float, speed: float):
    self.target, self.y_end, self.speed = np.array(target), y_end, speed
    self.reset()

  def reset(self) -> None:
    self.origin: np.ndarray | None = None
    self.dir = np.array([0.0, 1.0])

  def relocalize(self) -> None:
    pass

  def command(self, s: CourseState):
    if s.y >= self.y_end:
      return None
    if self.origin is None:
      self.origin = np.array([s.ball_x, s.ball_y])
      d = self.target - self.origin
      self.dir = d / max(np.linalg.norm(d), 1e-6)
    yaw_ref = math.atan2(self.dir[1], self.dir[0])
    rel = np.array([s.x, s.y]) - self.origin
    off = self.dir[0] * rel[1] - self.dir[1] * rel[0]  # >0: robot left of the line
    eyaw = math.atan2(math.sin(yaw_ref - s.yaw), math.cos(yaw_ref - s.yaw))
    return self.speed, float(np.clip(-1.0 * off, -0.2, 0.2)), float(np.clip(2.0 * eyaw, -WZ_MAX, WZ_MAX))


class CourseFollower:
  """Drives the default route: rough -> stairs -> zig-zag -> ball -> hurdles."""

  def __init__(self, c: CourseCfg, speed_scale: float = 1.0, kick_speed: float = 0.8):
    L = c.L
    bx, by = c.ball_pos[0], c.ball_pos[1]
    zig = []
    for f in c.fins():
      zig += [Leg(f.x + 0.3, f.gap_y, 0.5, 0.25, 0.4), Leg(f.x - 0.3, f.gap_y, 0.5, 0.25, 0.4)]
    # Line up south of the ball, facing the goal (north): walk west below the
    # ball, stop under it, turn to face north, then step up behind it.
    under_y = by - 0.55
    route_a = PathTask(c, (0.0, 0.0), [
      Leg(L, 0.0), Leg(L, L), *zig,
      Leg(bx + 0.8, under_y, 0.3, 0.3, 0.4), Leg(bx, under_y, 0.25, 0.0, 0.3),
    ], speed_scale)
    push_end_y = c.top_y1 - 0.7  # stop well before the goal wall; the ball rolls on
    route_b = PathTask(c, (bx, push_end_y), [
      Leg(0.0, L, 0.5), Leg(0.0, 0.0), Leg(0.0, -c.stem_length + 0.4),
    ], speed_scale)
    self.tasks = [
      route_a,
      PoseTask(bx, under_y, math.pi / 2, tol=0.25),  # turn in place
      PoseTask(bx, by - 0.38, math.pi / 2, tol=0.04, x_from_ball=True),
      PushTask((c.goal_centre_x, c.top_y1 + 0.3), push_end_y, kick_speed),
      route_b,
    ]
    self.k = 0

  def reset(self) -> None:
    self.k = 0
    for t in self.tasks:
      t.reset()

  def on_respawn(self) -> None:
    self.tasks[min(self.k, len(self.tasks) - 1)].relocalize()

  def command(self, s: CourseState) -> tuple[float, float, float]:
    while self.k < len(self.tasks):
      task = self.tasks[self.k]
      cmd = task.command(s)
      if cmd is not None:
        return cmd
      self.k += 1
    return 0.0, 0.0, 0.0
