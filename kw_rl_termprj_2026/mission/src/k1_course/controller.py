"""Glue between env, referee, drivers and the locomotion policy.

[OPEN] You may change or replace the controller, e.g. to switch between
several policies, add a state machine, or feed extra inputs to your policy.
The only rule: call ``referee.step()`` once per control step, before the
policy, and give respawned envs a zero action (both done here already).

A ``CourseController`` is a policy callable (obs -> actions), so it plugs
straight into mjlab's viewer as well as a headless loop. Each call
  1. lets the referee advance (lap timer, wall hits, falls, respawns),
  2. asks each env's driver for a velocity command (vx, vy, wz),
  3. writes the command into the base_velocity command term and the actor obs,
  4. runs the locomotion policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


@dataclass
class CourseState:
  """What a driver sees each control step (course frame, metres / radians)."""

  env_id: int
  t: float
  """Simulation time since the last env reset [s]."""
  dt: float
  """Control step [s]."""
  x: float
  y: float
  z: float
  yaw: float
  ball_x: float
  ball_y: float
  lap_status: str
  """waiting | running | finished | bonus | dnf"""
  checkpoints: int
  """Checkpoints passed (0-4): rough, stairs, goal, hurdles."""


class Driver(Protocol):
  """Produces the velocity command for one env.

  Command limits the pretrained policy was trained for:
  vx 0..1.5 m/s (no backward), vy -0.5..0.5 m/s, wz -1..1 rad/s.
  """

  def reset(self) -> None: ...
  def command(self, state: CourseState) -> tuple[float, float, float]: ...


def find_command_slice(env) -> slice | None:
  """Where the velocity command sits inside obs["actor"]."""
  om = env.unwrapped.observation_manager
  start = 0
  for name, dims in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
    size = int(np.prod(dims))
    if "command" in name:
      return slice(start, start + size) if size == 3 else None
    start += size
  return None


class CourseController:
  def __init__(self, env, policy, referee, drivers: list[Driver]):
    self.env, self.u = env, env.unwrapped
    self.policy, self.referee = policy, referee
    self.n = self.u.num_envs
    if len(drivers) != self.n:
      raise ValueError(f"need one driver per env ({self.n}), got {len(drivers)}")
    self.drivers = drivers
    self.dt = self.u.step_dt
    self.term = self.u.command_manager.get_term("base_velocity")
    self.cmd_slice = find_command_slice(env)
    self.robot, self.ball = self.u.scene["robot"], self.u.scene["ball"]
    self.last_cmd = np.zeros((self.n, 3), dtype=np.float32)

  def states(self) -> list[CourseState]:
    u = self.u
    origins = u.scene.env_origins
    pos = (self.robot.data.root_link_pos_w - origins).cpu().numpy()
    yaw = self.robot.data.heading_w.cpu().numpy()
    ball = (self.ball.data.root_link_pos_w - origins).cpu().numpy()
    ep = u.episode_length_buf.cpu().numpy()
    out = []
    for i in range(self.n):
      tm = self.referee.timers[i]
      out.append(CourseState(
        env_id=i, t=float(ep[i]) * self.dt, dt=self.dt,
        x=float(pos[i, 0]), y=float(pos[i, 1]), z=float(pos[i, 2]), yaw=float(yaw[i]),
        ball_x=float(ball[i, 0]), ball_y=float(ball[i, 1]),
        lap_status=tm.status, checkpoints=tm.checkpoints,
      ))
    return out

  def __call__(self, obs) -> torch.Tensor:
    restarted, respawned = self.referee.step()
    for i in range(self.n):
      if restarted[i]:
        self.drivers[i].reset()
      if respawned[i] and hasattr(self.drivers[i], "on_respawn"):
        self.drivers[i].on_respawn()

    cmds = np.zeros((self.n, 3), dtype=np.float32)
    for i, s in enumerate(self.states()):
      if self.referee.retired[i] or respawned[i]:
        continue
      cmds[i] = self.drivers[i].command(s)
    self.last_cmd = cmds

    c = torch.as_tensor(cmds, device=self.term.vel_command_b.device)
    self.term.vel_command_b[:] = c
    self.term.is_standing_env[:] = False
    self.term.is_heading_env[:] = False
    if self.cmd_slice is not None:
      obs["actor"][:, self.cmd_slice] = c
    actions = self.policy(obs)
    for i in range(self.n):
      if respawned[i]:
        actions[i] = 0.0  # default pose for the first step after a respawn
    return actions


def summarize(rows: list[dict]) -> str:
  n = len(rows)
  if n == 0:
    return "no runs recorded"
  ok = [r for r in rows if r["status"] in ("finished", "bonus")]
  laps = np.array([float(r["lap_time_s"]) for r in ok]) if ok else np.array([])
  lines = [f"runs: {n}   lap completed: {len(ok)}/{n}   goal scored: "
           f"{sum(int(r['goal_scored']) for r in rows)}/{n}   bonus: {sum(int(r['bonus']) for r in rows)}/{n}"]
  if len(laps):
    lines.append(f"lap time [s]: mean {laps.mean():.1f}  std {laps.std():.1f}  min {laps.min():.1f}  max {laps.max():.1f}"
                 f"   ({laps.mean() / 60:.2f} min)")
    names = ["1_rough", "2_stairs", "3_goal", "4_hurdles", "5_to_finish"]
    keys = ["split_1_rough_s", "split_2_stairs_s", "split_3_goal_s", "split_4_hurdles_s", "split_5_to_finish_s"]
    parts = []
    for nm, k in zip(names, keys):
      v = [float(r[k]) for r in ok if r[k] != ""]
      parts.append(f"{nm} {np.mean(v):.1f}" if v else f"{nm} -")
    lines.append("mean splits [s]: " + "  ".join(parts))
  hits = [int(r["wall_hits"]) for r in rows]
  resp = [int(r["respawns"]) for r in rows]
  lines.append(f"wall hits: mean {np.mean(hits):.1f} (max {max(hits)})   respawns: mean {np.mean(resp):.1f} (max {max(resp)})")
  fails: dict[str, int] = {}
  for r in rows:
    if r["status"] not in ("finished", "bonus"):
      key = f"{r['status']}: {r['fail_reason']}"
      fails[key] = fails.get(key, 0) + 1
  for k, v in fails.items():
    lines.append(f"  {v} x {k}")
  return "\n".join(lines)

