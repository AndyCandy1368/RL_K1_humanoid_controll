"""Referee: lap timing, wall hits, falls and respawns for every env.

[PROTECTED] Do not modify. Everything that decides a run's score lives here
(together with lap_timer.py); evaluation uses this exact version. Read it to
understand the rules, and use its read-only accessors (``timers``, ``hud``,
``results``) from your own code.

Rules implemented here
  * Lap time: simulation time from the start line to the lap line (LapTimer).
  * Wall hits: a new contact between any robot geom and the wall body (outer
    walls, central block, zig-zag fins, goal frame). Floor, rough terrain,
    stairs, hurdles and the ball never count. Contacts closer together than
    ``wall_hit_gap`` seconds count once.
  * Falls: root lower than ``CourseCfg.fall_height`` above the ground, or
    torso tilted more than ``fall_tilt_deg``.
      fall_mode="respawn": the run continues; the robot is respawned on R
                           (or automatically after ``auto_respawn_delay``).
      fall_mode="dnf":     the run ends as DNF.
  * Respawn (R key): the robot is put back in its default standing pose at
    the nearest free spot, facing the same way. Every respawn is counted.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mjlab.sensor import ContactMatch, ContactSensorCfg

from .course_cfg import CourseCfg
from .lap_timer import LapTimer, append_csv
from .terrain import WALL_BODY

WALL_SENSOR = "wall_contact"


def wall_contact_sensor_cfg(decimation: int) -> ContactSensorCfg:
  """Contact sensor between the whole robot and the wall body."""
  return ContactSensorCfg(
    name=WALL_SENSOR,
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="body", pattern=WALL_BODY),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=decimation,  # catch contacts between policy steps too
  )


@dataclass
class RefereeCfg:
  fall_mode: str = "respawn"
  """"respawn" (run continues, R respawns) or "dnf" (a fall ends the run)."""
  auto_respawn_delay: float | None = None
  """fall_mode="respawn" only: respawn automatically after this many seconds
  on the ground (None = wait for the R key)."""
  max_lap_time: float = 600.0
  bonus_timeout: float = 40.0
  """Time allowed after the lap line to clear the bonus finish."""
  stuck_timeout: float | None = None
  """DNF when the root moves less than 0.5 m in this many seconds (None = off)."""
  wall_hit_gap: float = 0.3
  fall_tilt_deg: float = 70.0
  one_shot: bool = False
  """True: each env runs once, then stops (headless statistics)."""


class Referee:
  def __init__(self, env, course: CourseCfg, cfg: RefereeCfg | None = None,
               csv_path: Path | None = None, meta: dict | None = None, verbose: bool = True):
    self.u = env.unwrapped
    self.c = course
    self.cfg = cfg or RefereeCfg()
    self.csv_path, self.meta, self.verbose = csv_path, meta or {}, verbose
    self.n = self.u.num_envs
    self.dt = self.u.step_dt
    self.robot = self.u.scene["robot"]
    self.ball = self.u.scene["ball"]
    self.sensor = self.u.scene.sensors.get(WALL_SENSOR)
    self.results: list[dict] = []
    self.run_counter = 0
    self._lock = threading.Lock()
    self._respawn_requests: set[int] = set()
    self.timers = [LapTimer(course) for _ in range(self.n)]
    self.retired = [False] * self.n
    self.fallen_since: list[float | None] = [None] * self.n
    self._recorded = [False] * self.n
    self._last_ep = [0] * self.n
    self._last_contact = [-math.inf] * self.n
    self._lap_finish_t: list[float | None] = [None] * self.n
    self._stuck_mark = [(0.0, 0.0, 0.0)] * self.n
    self._t = [0.0] * self.n

  # -- public API ---------------------------------------------------------------
  def request_respawn(self, env_id: int = 0) -> None:
    """Thread-safe: ask for a respawn; it happens at the next control step."""
    with self._lock:
      self._respawn_requests.add(int(env_id))

  @property
  def all_done(self) -> bool:
    return all(self.retired)

  def step(self) -> tuple[list[bool], list[bool]]:
    """Advance the referee by one control step (call before the policy).

    Returns (restarted, respawned) per env: ``restarted`` = a new run began
    (episode reset); ``respawned`` = the robot was just respawned and should
    get a zero action this step.
    """
    u, c = self.u, self.c
    origins = u.scene.env_origins
    pos = (self.robot.data.root_link_pos_w - origins).cpu().numpy()
    ball = (self.ball.data.root_link_pos_w - origins).cpu().numpy()
    tilt_cos = (-self.robot.data.projected_gravity_b[:, 2]).cpu().numpy()
    ep = u.episode_length_buf.cpu().numpy()
    contact = self._wall_contact()
    with self._lock:
      requests, self._respawn_requests = self._respawn_requests, set()

    restarted, respawned = [False] * self.n, [False] * self.n
    for i in range(self.n):
      log = self._log(i)
      tm = self.timers[i]
      x, y, z = (float(v) for v in pos[i])
      t = float(ep[i]) * self.dt
      self._t[i] = t

      if ep[i] < self._last_ep[i]:  # episode reset (Enter key / termination)
        if tm.started and not tm.done:
          px, py = tm._prev or (x, y)
          tm.fail("fell (termination) / reset", px, py, log=log)
        if tm.started:
          self._record(i)
        if self.cfg.one_shot:
          self.retired[i] = True
        else:
          self._restart(i)
          tm = self.timers[i]
          restarted[i] = True
          log("[lap] reset -> new run")
      self._last_ep[i] = int(ep[i])
      if self.retired[i]:
        continue

      tm.update(t, x, y, float(ball[i, 0]), float(ball[i, 1]), log=log)

      # Wall hits (counted until the lap is over).
      if contact[i]:
        if t - self._last_contact[i] > self.cfg.wall_hit_gap and tm.status in ("waiting", "running"):
          tm.wall_hits += 1
        self._last_contact[i] = t

      # Falls.
      down = (z - c.ground_height(x, y) < c.fall_height
              or tilt_cos[i] < math.cos(math.radians(self.cfg.fall_tilt_deg)))
      if not down:
        self.fallen_since[i] = None
      elif self.fallen_since[i] is None:
        self.fallen_since[i] = t
        if not tm.done:
          log(f"[lap] fell at ({x:.2f}, {y:.2f})")
      if self.cfg.fall_mode == "dnf" and down and not tm.done:
        tm.fail("fell", x, y, log=log)
      delay = self.cfg.auto_respawn_delay
      if (self.cfg.fall_mode == "respawn" and delay is not None and self.fallen_since[i] is not None
          and t - self.fallen_since[i] >= delay):
        requests.add(i)

      if i in requests and self.cfg.fall_mode == "respawn":
        self._respawn(i)
        respawned[i] = True
        if not tm.done:
          tm.respawns += 1
        log(f"[lap] respawn #{tm.respawns} at ({x:.2f}, {y:.2f})")

      # Time limits.
      if tm.status == "finished" and self._lap_finish_t[i] is None:
        self._lap_finish_t[i] = t
      if tm.status == "finished" and t - self._lap_finish_t[i] > self.cfg.bonus_timeout:
        tm.fail("bonus timeout", x, y, log=log)
      if tm.started and tm.status == "running" and t - tm.t_start > self.cfg.max_lap_time:
        tm.fail("lap timeout", x, y, log=log)
      if self.cfg.stuck_timeout is not None and tm.status == "running":
        t0, x0, y0 = self._stuck_mark[i]
        if math.hypot(x - x0, y - y0) > 0.5:
          self._stuck_mark[i] = (t, x, y)
        elif t - t0 > self.cfg.stuck_timeout:
          tm.fail("stuck (no progress)", x, y, log=log)

      if tm.done:
        self._record(i)
        if self.cfg.one_shot:
          self.retired[i] = True
    return restarted, respawned

  def finalize(self) -> None:
    """Record every env that has not produced a result yet (timeouts)."""
    for i in range(self.n):
      if not self._recorded[i] and self.timers[i].started:
        if self.timers[i].status == "finished":
          self.timers[i].close_bonus()
        self._record(i)

  def hud(self, i: int = 0) -> list[tuple[str, str]]:
    """Scoreboard rows (label, value) for env i."""
    tm = self.timers[i]
    lap = tm.elapsed(self._t[i])
    if tm.status == "waiting":
      status = "WAITING (cross start)"
    elif tm.status == "running":
      status = f"RUNNING  CP {tm.checkpoints}/4"
    elif tm.status == "finished":
      status = "LAP DONE  bonus: go!" if not tm.done else "LAP DONE"
    elif tm.status == "bonus":
      status = "LAP DONE + BONUS"
    else:
      status = f"DNF: {tm.fail_reason}"
    rows = [
      ("Lap time", "--" if lap is None else f"{lap:7.2f} s"),
      ("Status", status),
      ("Goal", "YES" if tm.goal_scored else "no"),
      ("Wall hits", str(tm.wall_hits)),
      ("Respawns (R)", str(tm.respawns)),
    ]
    if tm.bonus_time is not None:
      rows.append(("Bonus", f"{tm.bonus_time:7.2f} s"))
    if self.fallen_since[i] is not None and self.cfg.fall_mode == "respawn":
      rows.append(("FALLEN", "press R"))
    return rows

  # -- internals ----------------------------------------------------------------
  def _log(self, i):
    def f(msg):
      if self.verbose:
        print(msg if self.n == 1 else f"[env {i:02d}] {msg}")
    return f

  def _record(self, i: int) -> None:
    if self._recorded[i]:
      return
    self._recorded[i] = True
    self.run_counter += 1
    row = self.timers[i].row(run=self.run_counter, **self.meta)
    self.results.append(row)
    if self.csv_path is not None:
      append_csv(self.csv_path, [row])

  def _restart(self, i: int) -> None:
    self.timers[i] = LapTimer(self.c)
    self._recorded[i] = False
    self.fallen_since[i] = None
    self._last_contact[i] = -math.inf
    self._lap_finish_t[i] = None
    self._stuck_mark[i] = (0.0, 0.0, 0.0)

  def _wall_contact(self) -> np.ndarray:
    if self.sensor is None:
      return np.zeros(self.n, dtype=bool)
    d = self.sensor.data
    hit = d.found.reshape(self.n, -1) > 0
    if d.force_history is not None:
      hit = hit | (d.force_history.norm(dim=-1) > 1e-6).reshape(self.n, -1)
    return hit.any(dim=1).cpu().numpy()

  def _respawn(self, i: int) -> None:
    """Default standing pose at the nearest free spot, same heading."""
    u, r, c = self.u, self.robot, self.c
    ids = torch.tensor([i], device=u.device, dtype=torch.long)
    origin = u.scene.env_origins[i]
    p = (r.data.root_link_pos_w[i] - origin).cpu().numpy()
    x, y = c.respawn_point(float(p[0]), float(p[1]))
    yaw = float(r.data.heading_w[i])
    on_rough = c.rough_x0 <= x <= c.rough_x1 and abs(y) <= c.half_w
    lift = 0.08 if on_rough else 0.03
    z = c.ground_height(x, y) + float(r.data.default_root_state[i, 2]) + lift
    root = r.data.default_root_state[ids].clone()
    root[:, 0:3] = torch.tensor([x, y, z], device=u.device) + origin
    root[:, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device=u.device)
    root[:, 7:13] = 0.0
    r.write_root_state_to_sim(root, env_ids=ids)
    r.write_joint_state_to_sim(r.data.default_joint_pos[ids].clone(),
                               r.data.default_joint_vel[ids].clone(), env_ids=ids)
    r.reset(ids)
    u.action_manager.reset(ids)
    u.sim.forward()
    self.fallen_since[i] = None
