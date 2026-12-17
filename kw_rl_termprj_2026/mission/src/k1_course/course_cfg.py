"""Course specification: every dimension of the K1 mission-race course.

[OPEN] Map file. You may read and change it, e.g. to build your own training
terrains. Official evaluation always uses the default ``CourseCfg()``.

Coordinates (course frame, metres): x = east, y = north, z = up.
The loop centreline is the square (0,0)->(L,0)->(L,L)->(0,L)->(0,0), driven
counter-clockwise; the stem leaves the bottom-left corner cell to the south,
so the full route is a "P".

    sections in driving order
      1. rough terrain  bottom side (y = 0), driving +x
      2. stairs         right side  (x = L), driving +y
      3. soccer         top side    (y = L), driving -x, zig-zag walls + goal
      4. low hurdles    left side   (x = 0), driving -y
      5. bonus hurdle   stem        (x = 0), driving -y, not part of the lap

Reference robot dimensions (ROBOTIS AI Sapiens K1 Rev.1, default pose,
see scripts/measure_robot.py):
  shoulder width (L/R shoulder joint centres)  0.292 m
    -> track 0.90 (3x) + one shoulder width = 1.19 m
  knee joint height above sole                 0.342 m  -> high hurdle 0.35 m
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

K1_SHOULDER_WIDTH = 0.292
K1_KNEE_HEIGHT = 0.342

# Positions along a side are given for a reference loop of L = 12 m and scale
# with L / REFERENCE_L; obstacle sizes do not scale.
REFERENCE_L = 12.0


@dataclass(frozen=True)
class Fin:
  """A wall stub sticking into the soccer corridor (zig-zag section)."""

  x: float
  side: str  # "north" (outer wall) or "south" (central block)
  y0: float
  y1: float
  gap_y: float  # centre of the free gap next to this fin


@dataclass
class CourseCfg:
  # --- global -----------------------------------------------------------------
  L: float = 28.0 / 3
  """Loop centreline side length."""
  track_width: float = 0.90 + K1_SHOULDER_WIDTH
  """Clear corridor width (all sides except the soccer side)."""
  wall_thickness: float = 0.10
  wall_height: float = 1.5
  """Outer walls, zig-zag fins and the central block."""
  wall_alpha: float = 0.55
  """Wall transparency so the follow camera can see the robot."""
  stem_length: float = 5.0
  """Stem runs from the corner cell down to y = -stem_length."""
  floor_margin: float = 1.0
  border_width: float = 2.0
  seed: int = 7
  """Seed for the rough-terrain layout (fixed: every run sees the same course)."""

  # --- 1. rough terrain (bottom side, +x): one heightfield ----------------------
  rough_x0: float = 1.4
  """Rough section starts here (the timing start line is at x = 1.0)."""
  rough_end_gap: float = 1.0
  """Rough section ends at x = L - rough_end_gap."""
  rough_split: tuple[float, float] = (0.25, 0.75)
  """Fractions of the rough section: [rocks | left->right banks | rocks]."""
  bank_angle_deg: float = 8.0
  """Cross slope (perpendicular to travel). The first bank tilts the robot to
  the left (left side low), the second to the right."""
  bank_transition: float = 0.5
  """Length of each smooth twist between flat / left bank / right bank."""
  rock_density: float = 28.0
  """Rocks per m^2 in the two rock zones."""
  rock_height_1: tuple[float, float] = (0.03, 0.05)
  rock_height_2: tuple[float, float] = (0.03, 0.06)
  bank_rock_density: float = 10.0
  bank_rock_height: tuple[float, float] = (0.015, 0.035)
  rock_radius: tuple[float, float] = (0.04, 0.10)
  rough_noise: float = 0.01
  """Amplitude of smooth ground noise over the whole rough section."""
  hfield_resolution: float = 0.02

  # --- 2. stairs (right side, +y) ---------------------------------------------
  stairs_start_y: float = 2.0
  step_height: float = 0.11
  step_tread: float = 0.30
  num_steps: int = 6
  platform_length: float = 1.5

  # --- 3. soccer (top side, -x) -----------------------------------------------
  soccer_width_scale: float = 2.3
  """The soccer corridor is this many track widths wide. The extra width is
  added on the outer (north) side; the central block does not move."""
  fin_x: tuple[float, ...] = (9.6, 7.7, 5.8, 3.9)
  """Zig-zag fin positions (reference layout, driving order)."""
  fin_first_side: str = "north"
  """Side of the first fin; the following fins alternate. Driving -x, north is
  the robot's right."""
  fin_thickness: float = 0.10
  ball_radius: float = 0.11
  ball_mass: float = 0.43
  ball_x: float = 1.2
  ball_y_offset: float = 0.0
  """Ball start = (ball_x, soccer corridor centreline + ball_y_offset)."""
  goal_x: float | None = None
  """Goal centre x on the north wall (None: in line with the ball)."""
  goal_width: float = 0.60
  goal_height: float = 0.40
  goal_depth: float = 0.60
  goal_post_radius: float = 0.03

  # --- 4. low hurdles (left side, -y) -----------------------------------------
  low_hurdle_height: float = 0.143
  """0 disables the low hurdles."""
  low_hurdle_y: tuple[float, ...] = (9.0, 6.5, 4.0)
  hurdle_thickness: float = 0.10

  # --- 5. bonus (stem, -y) ----------------------------------------------------
  lap_end_y: float = -1.0
  high_hurdle_y: float = -2.0
  high_hurdle_height: float = 0.35
  """Knee height. 0 disables the bonus hurdle."""
  bonus_finish_y: float = -3.5

  # --- timing -----------------------------------------------------------------
  start_line_x: float = 1.0
  fall_height: float = 0.45
  """Root height above the local ground below which the robot counts as fallen."""

  # ---------------------------------------------------------------------------
  # Derived geometry. All values are in course coordinates.
  # ---------------------------------------------------------------------------
  @property
  def half_w(self) -> float:
    return self.track_width / 2

  @property
  def scale(self) -> float:
    return self.L / REFERENCE_L

  def sx(self, v: float) -> float:
    """Scale a reference-layout position along a side to the current L."""
    return v * self.scale

  # rough terrain
  @property
  def rough_x1(self) -> float:
    return self.L - self.rough_end_gap

  def rough_zones(self) -> dict[str, tuple[float, float]]:
    x0, x1 = self.rough_x0, self.rough_x1
    a, b = self.rough_split
    return {
      "rocks1": (x0, x0 + a * (x1 - x0)),
      "banks": (x0 + a * (x1 - x0), x0 + b * (x1 - x0)),
      "rocks2": (x0 + b * (x1 - x0), x1),
    }

  def bank_factor(self, x):
    """+1 = left bank (left side low), -1 = right bank, 0 = level. Smooth in x."""
    x = np.asarray(x, dtype=float)
    a, e = self.rough_zones()["banks"]
    m, T = (a + e) / 2, self.bank_transition

    def ramp(u):  # smoothstep 0..1
      u = np.clip(u, 0.0, 1.0)
      return u * u * (3 - 2 * u)

    up = ramp((x - a) / T)
    swap = 1 - 2 * ramp((x - (m - T)) / (2 * T))
    down = 1 - ramp((x - (e - T)) / T)
    b = up * swap * down
    return np.where((x < a) | (x > e), 0.0, b)

  def bank_height(self, x, y):
    """Banked surface height (no rocks). Travel is +x, so left = +y."""
    b = self.bank_factor(x)
    t = math.tan(math.radians(self.bank_angle_deg))
    return t * (np.abs(b) * self.half_w - b * np.asarray(y, dtype=float))

  # stairs
  @property
  def stairs_y0(self) -> float:
    return self.sx(self.stairs_start_y)

  @property
  def stairs_top_y(self) -> tuple[float, float]:
    """Extent of the top level (last up-tread + platform)."""
    y0 = self.stairs_y0 + (self.num_steps - 1) * self.step_tread
    return (y0, self.stairs_y0 + self.num_steps * self.step_tread + self.platform_length)

  @property
  def stairs_y1(self) -> float:
    """y where the last down-step reaches the floor."""
    return self.stairs_top_y[1] + (self.num_steps - 1) * self.step_tread

  def stair_treads(self):
    """(y_start, y_end, top_z) for every raised tread, including the platform."""
    out = []
    t, h, n = self.step_tread, self.step_height, self.num_steps
    for k in range(n - 1):
      out.append((self.stairs_y0 + k * t, self.stairs_y0 + (k + 1) * t, (k + 1) * h))
    top0, top1 = self.stairs_top_y
    out.append((top0, top1, n * h))
    for k in range(n - 1):
      out.append((top1 + k * t, top1 + (k + 1) * t, (n - 1 - k) * h))
    return out

  # soccer corridor
  @property
  def soccer_extra(self) -> float:
    """Extra width of the soccer corridor on its north side."""
    return (self.soccer_width_scale - 1.0) * self.track_width

  @property
  def top_y0(self) -> float:
    """South face of the soccer corridor (central block)."""
    return self.L - self.half_w

  @property
  def top_y1(self) -> float:
    """North face of the soccer corridor (outer wall, goal line)."""
    return self.L + self.half_w + self.soccer_extra

  def fins(self) -> list[Fin]:
    """Zig-zag fins in driving order. Each leaves a gap of one track width."""
    fin_len = self.soccer_extra
    sides = ("north", "south") if self.fin_first_side == "north" else ("south", "north")
    out = []
    for k, xr in enumerate(self.fin_x):
      side = sides[k % 2]
      if side == "north":
        y0, y1 = self.top_y1 - fin_len, self.top_y1
        gap = (self.top_y0 + y0) / 2
      else:
        y0, y1 = self.top_y0, self.top_y0 + fin_len
        gap = (y1 + self.top_y1) / 2
      out.append(Fin(self.sx(xr), side, y0, y1, gap))
    return out

  # hurdles
  @property
  def low_hurdles(self) -> tuple[float, ...]:
    if self.low_hurdle_height <= 0:
      return ()
    return self.low_hurdle_positions

  @property
  def low_hurdle_positions(self) -> tuple[float, ...]:
    """Hurdle y positions whether or not they are enabled."""
    return tuple(self.sx(y) for y in self.low_hurdle_y)

  # soccer
  @property
  def ball_pos(self) -> tuple[float, float, float]:
    return (self.ball_x, (self.top_y0 + self.top_y1) / 2 + self.ball_y_offset, self.ball_radius)

  @property
  def goal_centre_x(self) -> float:
    return self.ball_x if self.goal_x is None else self.goal_x

  def ball_scored(self, bx: float, by: float) -> bool:
    """Ball fully past the goal line, between the posts."""
    return (by > self.top_y1 + self.ball_radius
            and abs(bx - self.goal_centre_x) < self.goal_width / 2)

  # checkpoints
  @property
  def cp1_x(self) -> float:
    return self.L - 1.0

  @property
  def cp2_y(self) -> float:
    return self.stairs_y1 + 0.4

  @property
  def cp4_y(self) -> float:
    return min(self.low_hurdle_positions) - 1.0

  # extents
  def bounds(self) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) of every course element."""
    w, t = self.half_w, self.wall_thickness
    ymax = self.top_y1 + max(t, self.goal_depth) + 0.05
    return (-w - t, self.L + w + t, -self.stem_length, ymax)

  def corridors(self) -> dict[str, tuple[float, float, float, float]]:
    """Free floor of each side as (xmin, xmax, ymin, ymax), walls excluded."""
    w, L = self.half_w, self.L
    return {
      "rough": (-w, L + w, -w, w),
      "stairs": (L - w, L + w, -w, self.top_y1),
      "soccer": (-w, L + w, self.top_y0, self.top_y1),
      "hurdles": (-w, w, -self.stem_length, self.top_y1),
    }

  def ground_height(self, x: float, y: float) -> float:
    """Height of the walkable surface (banks and stairs; ignores rocks)."""
    w = self.half_w
    if self.L - w <= x <= self.L + w:
      for y0, y1, z in self.stair_treads():
        if y0 <= y < y1:
          return z
    if -w <= y <= w and self.rough_x0 <= x <= self.rough_x1:
      return float(self.bank_height(x, y))
    return 0.0

  def respawn_point(self, x: float, y: float, margin: float = 0.3) -> tuple[float, float]:
    """Closest free spot to (x, y): inside a corridor, clear of walls and fins,
    and on the approach side of a fin or hurdle the robot was lying on."""
    best, best_d = (x, y), math.inf
    for xmin, xmax, ymin, ymax in self.corridors().values():
      px = min(max(x, xmin + margin), xmax - margin)
      py = min(max(y, ymin + margin), ymax - margin)
      d = math.hypot(px - x, py - y)
      if d < best_d:
        best, best_d = (px, py), d
    px, py = best
    for f in self.fins():  # soccer is driven -x: approach side is +x
      if abs(px - f.x) < self.fin_thickness / 2 + margin and f.y0 - margin < py < f.y1 + margin:
        px = f.x + self.fin_thickness / 2 + margin
    ht = self.hurdle_thickness / 2 + margin  # hurdles are driven -y: approach side is +y
    hurdles = list(self.low_hurdles) + ([self.high_hurdle_y] if self.high_hurdle_height > 0 else [])
    if abs(px) <= self.half_w:
      for hy in hurdles:
        if abs(py - hy) < ht:
          py = hy + ht
    return px, py

  def path_length(self) -> float:
    return 4 * self.L + self.stem_length


class RoughProfile:
  """Heightfield of the rough section: smooth noise + banks + dome rocks.

  Deterministic for a given CourseCfg (uses course.seed).
  """

  def __init__(self, c: CourseCfg):
    self.c = c
    w, res = c.half_w, c.hfield_resolution
    self.x0, self.x1 = c.rough_x0, c.rough_x1
    self.nx = int(round((self.x1 - self.x0) / res)) + 1
    self.ny = int(round(2 * w / res)) + 1
    self.xs = np.linspace(self.x0, self.x1, self.nx)
    self.ys = np.linspace(-w, w, self.ny)
    rng = np.random.default_rng(c.seed)
    X, Y = np.meshgrid(self.xs, self.ys)  # (ny, nx): row = y, col = x (MuJoCo order)
    H = c.bank_height(X, Y)

    # Smooth low-amplitude noise, faded to zero at the section ends.
    if c.rough_noise > 0:
      from scipy.ndimage import zoom

      coarse = rng.uniform(-1, 1, size=(max(self.ny // 8, 2), max(self.nx // 8, 2)))
      noise = zoom(coarse, (self.ny / coarse.shape[0], self.nx / coarse.shape[1]), order=3)
      noise = noise[: self.ny, : self.nx]
      fade = np.clip(np.minimum(X - self.x0, self.x1 - X) / 0.3, 0, 1)
      H = H + c.rough_noise * noise * fade

    # Dome-shaped rocks (they sit on the banked surface).
    self.rocks = []
    zones = c.rough_zones()
    plan = [
      (zones["rocks1"], c.rock_density, c.rock_height_1),
      (zones["banks"], c.bank_rock_density, c.bank_rock_height),
      (zones["rocks2"], c.rock_density, c.rock_height_2),
    ]
    R = np.zeros_like(H)
    rmax = c.rock_radius[1]
    for (za, zb), density, (hmin, hmax) in plan:
      n = int(round(density * (zb - za) * 2 * w))
      for _ in range(n):
        r = rng.uniform(*c.rock_radius)
        x = rng.uniform(max(za, self.x0 + rmax), min(zb, self.x1 - rmax))
        y = rng.uniform(-w + r, w - r)
        h = rng.uniform(hmin, hmax)
        self.rocks.append((x, y, r, h))
        d2 = ((X - x) ** 2 + (Y - y) ** 2) / r**2
        R = np.maximum(R, h * np.sqrt(np.clip(1 - d2, 0, None)))
    H = H + R
    self.H = np.clip(H, 0.0, None)
