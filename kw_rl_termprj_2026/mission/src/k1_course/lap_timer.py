"""Lap timer (simulation time) for the mission course, one per env.

[PROTECTED] Do not modify. This file defines how runs are timed and scored;
evaluation uses this exact version.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

from .course_cfg import CourseCfg

CP_NAMES = ("1_rough", "2_stairs", "3_goal", "4_hurdles")
CSV_FIELDS = [
  "timestamp", "run", "mode", "policy", "L", "low_hurdle_h", "high_hurdle_h",
  "status", "lap_time_s", "split_1_rough_s", "split_2_stairs_s", "split_3_goal_s",
  "split_4_hurdles_s", "split_5_to_finish_s", "goal_scored", "bonus", "bonus_time_s",
  "wall_hits", "respawns", "fail_reason", "fail_x", "fail_y",
]


@dataclass
class LapTimer:
  course: CourseCfg
  started: bool = False
  t_start: float = 0.0
  cp_times: list = field(default_factory=lambda: [None] * 4)
  goal_scored: bool = False
  lap_time: float | None = None
  bonus_time: float | None = None
  status: str = "waiting"  # waiting | running | finished | bonus | dnf
  wall_hits: int = 0
  respawns: int = 0
  fail_reason: str = ""
  fail_xy: tuple[float, float] = (float("nan"), float("nan"))
  _prev: tuple[float, float] | None = None

  _bonus_closed: bool = False

  @property
  def done(self) -> bool:
    return self.status in ("bonus", "dnf") or (self.status == "finished" and self._bonus_closed)

  @property
  def checkpoints(self) -> int:
    return sum(v is not None for v in self.cp_times)

  def elapsed(self, t: float) -> float | None:
    """Lap time shown on screen: running clock, or the final lap time."""
    if not self.started:
      return None
    if self.lap_time is not None and self.status in ("finished", "bonus"):
      return self.lap_time
    if self.status == "dnf":
      return None
    return t - self.t_start

  def update(self, t: float, x: float, y: float, bx: float, by: float, log=print) -> None:
    """Advance with the robot root (x, y) and ball (bx, by) in course coords."""
    c = self.course
    prev = self._prev or (x, y)
    self._prev = (x, y)
    if self.status in ("dnf", "bonus"):
      return
    if not self.goal_scored and c.ball_scored(bx, by):
      self.goal_scored = True
      if self.started:
        log(f"[lap] GOAL!  t={t - self.t_start:7.2f}s")

    if not self.started:
      if prev[0] < c.start_line_x <= x and abs(y) < c.half_w + 0.2:
        self.started, self.t_start, self.status = True, t, "running"
        log("[lap] START (crossed x = %.1f m)" % c.start_line_x)
      return

    lt = t - self.t_start
    cps = self.cp_times
    if self.status == "running":
      if cps[0] is None and x > c.cp1_x and abs(y) < c.half_w + 0.2:
        cps[0] = lt
        log(f"[lap] CP1 rough terrain  {lt:7.2f}s")
      elif cps[0] is not None and cps[1] is None and y > c.cp2_y and x > c.L / 2:
        cps[1] = lt
        log(f"[lap] CP2 stairs         {lt:7.2f}s")
      elif cps[1] is not None and cps[2] is None and self.goal_scored:
        cps[2] = lt
        log(f"[lap] CP3 goal           {lt:7.2f}s")
      elif cps[2] is not None and cps[3] is None and y < c.cp4_y and x < c.L / 2:
        cps[3] = lt
        log(f"[lap] CP4 low hurdles    {lt:7.2f}s")
      if prev[1] > c.lap_end_y >= y and abs(x) < c.half_w + 0.2 and cps[0] is not None:
        self.lap_time = lt
        missing = [CP_NAMES[i] for i, v in enumerate(cps) if v is None]
        if missing:
          self.status, self.fail_reason = "dnf", "missed " + ",".join(missing)
          self.fail_xy = (x, y)
          log(f"[lap] crossed the lap line at {lt:.2f}s but missed: {missing} -> DNF")
        else:
          self.status = "finished"
          log(f"[lap] LAP FINISHED  {lt:7.2f}s  ({lt / 60:.2f} min)")
    elif self.status == "finished":
      if prev[1] > c.bonus_finish_y >= y:
        self.bonus_time = lt
        self.status = "bonus"
        log(f"[lap] BONUS finish   {lt:7.2f}s")

  def fail(self, reason: str, x: float, y: float, log=print) -> None:
    if self.status in ("dnf", "bonus"):
      return
    if self.status == "finished":
      self._bonus_closed = True  # lap counts; bonus failed
      log(f"[lap] bonus failed: {reason}")
      return
    self.status, self.fail_reason, self.fail_xy = "dnf", reason, (x, y)
    log(f"[lap] DNF: {reason} at ({x:.2f}, {y:.2f})")

  def close_bonus(self) -> None:
    self._bonus_closed = True

  def splits(self) -> list[float | None]:
    """Durations of the 5 sections (rough, stairs, goal, hurdles, to finish)."""
    marks = [0.0, *self.cp_times, self.lap_time]
    out = []
    for a, b in zip(marks[:-1], marks[1:]):
      out.append(None if a is None or b is None else b - a)
    return out

  def row(self, **meta) -> dict:
    s = self.splits()
    f = lambda v: "" if v is None else f"{v:.2f}"  # noqa: E731
    return {
      "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
      **meta,
      "status": self.status if self.status != "running" else "timeout",
      "lap_time_s": f(self.lap_time if self.status in ("finished", "bonus") else None),
      "split_1_rough_s": f(s[0]), "split_2_stairs_s": f(s[1]), "split_3_goal_s": f(s[2]),
      "split_4_hurdles_s": f(s[3]), "split_5_to_finish_s": f(s[4]),
      "goal_scored": int(self.goal_scored),
      "bonus": int(self.status == "bonus"),
      "bonus_time_s": f(self.bonus_time),
      "wall_hits": self.wall_hits,
      "respawns": self.respawns,
      "fail_reason": self.fail_reason,
      "fail_x": f"{self.fail_xy[0]:.2f}", "fail_y": f"{self.fail_xy[1]:.2f}",
    }


def append_csv(path: Path, rows: list[dict]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  new = not path.exists()
  with path.open("a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if new:
      w.writeheader()
    for r in rows:
      w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
