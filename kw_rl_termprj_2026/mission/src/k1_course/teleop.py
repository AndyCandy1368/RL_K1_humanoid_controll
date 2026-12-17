"""Keyboard driver: a small Tk "K1 Teleop" window next to the MuJoCo viewer.

[OPEN] Change keys, speeds or the window as you like.

The MuJoCo viewer only reports key presses (no releases) and already uses most
letter keys, so hold-to-drive keys live in this separate window.
Click the window, then hold:
  W / Up        forward (Shift = fast)      backward was never trained
  A / D         strafe left / right
  Q / E, Left / Right   turn left / right
  Space         stop
  R             respawn (same as R in the MuJoCo viewer)
"""

from __future__ import annotations

import threading
import time
from typing import Callable

VX_MAX, VY_MAX, WZ_MAX = 1.5, 0.5, 1.0  # command ranges the pretrained policy was trained on
ACC = (1.5, 1.5, 3.0)  # command slew limits per second


class Teleop:
  """Driver for env 0. ``on_respawn_key`` is called when R is pressed."""

  def __init__(self, on_respawn_key: Callable[[], None] | None = None):
    self.lock = threading.Lock()
    self.held: dict[str, float] = {}
    self.speed = {"vx": 0.5, "vx_fast": 1.0, "vy": 0.3, "wz": 0.8}
    self.cmd = [0.0, 0.0, 0.0]
    self.alive = True
    self.on_respawn_key = on_respawn_key

  # Driver interface.
  def reset(self) -> None:
    self.cmd = [0.0, 0.0, 0.0]

  def command(self, state) -> tuple[float, float, float]:
    return tuple(self.step(state.dt))

  def _held(self, *keys: str) -> bool:
    return any(k in self.held for k in keys)

  def target(self) -> list[float]:
    with self.lock:
      fwd = self._held("w", "up")
      fast = self._held("shift_l", "shift_r")
      vx = (self.speed["vx_fast"] if fast else self.speed["vx"]) if fwd else 0.0
      vy = self.speed["vy"] * (self._held("a") - self._held("d"))
      wz = self.speed["wz"] * (self._held("q", "left") - self._held("e", "right"))
    return [min(max(vx, 0.0), VX_MAX), max(-VY_MAX, min(vy, VY_MAX)), max(-WZ_MAX, min(wz, WZ_MAX))]

  def step(self, dt: float) -> list[float]:
    tgt = self.target()
    for i in range(3):
      lim = ACC[i] * dt
      self.cmd[i] += max(-lim, min(tgt[i] - self.cmd[i], lim))
    return list(self.cmd)

  def stop(self) -> None:
    with self.lock:
      self.held.clear()
    self.cmd = [0.0, 0.0, 0.0]

  def start_window(self) -> threading.Thread:
    th = threading.Thread(target=self._window, daemon=True)
    th.start()
    return th

  def _window(self) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("K1 Teleop")
    root.attributes("-topmost", True)
    root.geometry("+40+40")
    tk.Label(root, justify="left", font=("monospace", 10), text=(
      "Click here, then hold keys:\n"
      "  W/Up  forward     Shift  faster\n"
      "  A/D   strafe      Q/E, Left/Right  turn\n"
      "  Space stop        R  respawn\n"
      "  (no backward: untrained)"
    )).pack(padx=8, pady=6)

    def slider(label, key, hi):
      s = tk.Scale(root, from_=0.0, to=hi, resolution=0.05, orient="horizontal",
                   length=280, label=label,
                   command=lambda v: self.speed.__setitem__(key, float(v)))
      s.set(self.speed[key])
      s.pack(padx=8)

    slider("forward speed [m/s]", "vx", VX_MAX)
    slider("forward + Shift [m/s]", "vx_fast", VX_MAX)
    slider("strafe speed [m/s]", "vy", VY_MAX)
    slider("turn rate [rad/s]", "wz", WZ_MAX)
    cmd_lbl = tk.Label(root, font=("monospace", 11, "bold"))
    cmd_lbl.pack(pady=(6, 8))

    # X11 auto-repeat sends release+press pairs while a key is held; only
    # treat a release as real if no press follows within the debounce time.
    pending: dict[str, str] = {}

    def on_press(e):
      k = e.keysym.lower()
      if k == "space":
        self.stop()
        return
      if k == "r":
        if self.on_respawn_key is not None:
          self.on_respawn_key()
        return
      if k in pending:
        root.after_cancel(pending.pop(k))
      with self.lock:
        self.held[k] = time.time()

    def on_release(e):
      k = e.keysym.lower()

      def release():
        pending.pop(k, None)
        with self.lock:
          self.held.pop(k, None)

      pending[k] = root.after(80, release)

    def on_focus_out(_):
      with self.lock:
        self.held.clear()

    def refresh():
      if not self.alive:
        root.destroy()
        return
      vx, vy, wz = self.cmd
      cmd_lbl.config(text=f"cmd vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}")
      root.after(50, refresh)

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", on_release)
    root.bind("<FocusOut>", on_focus_out)
    root.protocol("WM_DELETE_WINDOW", lambda: None)  # close via the viewer
    refresh()
    root.mainloop()
