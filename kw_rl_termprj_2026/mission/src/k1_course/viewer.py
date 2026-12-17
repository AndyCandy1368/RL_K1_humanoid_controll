"""MuJoCo viewer for the course with an on-screen scoreboard.

[PROTECTED] The scoreboard (top-right: lap time, status, goal, wall hits,
respawns) and the R key binding must stay as they are.
[OPEN] Add your own on-screen text with ``extra_hud`` and your own keys with
``key_callback``; both are constructor arguments, no need to edit this file:

    def my_hud(env_idx):              # rows shown bottom-left
      return [("mode", "kick"), ("policy", "stairs")]

    def my_keys(keycode):             # runs on the viewer thread
      if keycode == ord("K"): ...

    CourseViewer(env, controller, referee, extra_hud=my_hud, key_callback=my_keys).run()

Viewer keys: R respawn, Enter reset (new run), Space pause, -/= speed,
P reward plots, ',' / '.' previous / next env.
"""

from __future__ import annotations

from typing import Callable

import mujoco

from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.native.keys import KEY_R

HudFn = Callable[[int], list[tuple[str, str]]]


def _columns(rows: list[tuple[str, str]]) -> tuple[str, str]:
  return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


class CourseViewer(NativeMujocoViewer):
  def __init__(self, env, policy, referee, extra_hud: HudFn | None = None, **kwargs):
    super().__init__(env, policy, **kwargs)
    self.referee = referee
    self.extra_hud = extra_hud

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    left = [
      ("Env", f"{self.env_idx + 1}/{self.env.num_envs}"),
      ("Sim", "PAUSED" if status.paused else f"RUNNING {status.speed_label}"),
      ("Realtime", f"{status.actual_realtime:.2f}x ({status.smoothed_fps:.0f} FPS)"),
    ]
    font = mujoco.mjtFontScale.mjFONTSCALE_150.value
    texts = [
      (font, mujoco.mjtGridPos.mjGRID_TOPLEFT.value, *_columns(left)),
      (font, mujoco.mjtGridPos.mjGRID_TOPRIGHT.value, *_columns(self.referee.hud(self.env_idx))),
    ]
    if self.extra_hud is not None:
      try:
        rows = self.extra_hud(self.env_idx)
        if rows:
          texts.append((font, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT.value, *_columns(rows)))
      except Exception as e:  # never let a HUD bug stop the run
        self.log(f"[WARN] extra_hud raised: {e}")
    viewer.set_texts(texts)

  def _safe_key_callback(self, key: int) -> None:
    if key == KEY_R:  # mjlab binds R to the debug-vis toggle; here R respawns.
      self.referee.request_respawn(self.env_idx)
      return
    super()._safe_key_callback(key)
