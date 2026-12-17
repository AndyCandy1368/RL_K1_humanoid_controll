"""Drive the pretrained K1 ONNX locomotion policy with the keyboard in the
MuJoCo native viewer.

A small "K1 Teleop" control window opens next to the viewer. Click it (focus)
and hold keys:
  W / Up       forward            (forward-only: backward was never trained)
  A / D        strafe left / right
  Q / E, Left / Right   turn left / right
  Shift (hold) faster forward
  Space        stop
Sliders in the window set the speeds. Viewer keys still work in the viewer
window (Enter = reset, Space = pause, mouse = camera).

  python tools/teleop_onnx.py               # stairs policy
  python tools/teleop_onnx.py --task flat   # flat-ground policy
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_onnx import TASKS, OnnxPolicy  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402
from mjlab.viewer import NativeMujocoViewer  # noqa: E402

# Trained command ranges for both K1 tasks (play config).
VX_MAX, VY_MAX, WZ_MAX = 1.5, 0.75, 1.0
# Command slew limits (per second) so key presses don't jerk the robot.
ACC = (1.5, 1.5, 3.0)


class Teleop:
  """Shared state between the Tk control window and the policy loop."""

  def __init__(self):
    self.lock = threading.Lock()
    self.held: dict[str, float] = {}  # key -> last press time
    self.speed = {"vx": 0.6, "vx_fast": 1.2, "vy": 0.4, "wz": 0.8}
    self.target = [0.0, 0.0, 0.0]
    self.cmd = [0.0, 0.0, 0.0]
    self.alive = True

  def _is_held(self, *keys: str) -> bool:
    return any(k in self.held for k in keys)

  def compute_target(self) -> list[float]:
    with self.lock:
      fwd = self._is_held("w", "up")
      fast = self._is_held("shift_l", "shift_r")
      vx = (self.speed["vx_fast"] if fast else self.speed["vx"]) if fwd else 0.0
      vy = self.speed["vy"] * (self._is_held("a") - self._is_held("d"))
      wz = self.speed["wz"] * (self._is_held("q", "left") - self._is_held("e", "right"))
    return [min(max(vx, 0.0), VX_MAX), max(-VY_MAX, min(vy, VY_MAX)), max(-WZ_MAX, min(wz, WZ_MAX))]

  def step(self, dt: float) -> list[float]:
    tgt = self.compute_target()
    for i in range(3):
      d = tgt[i] - self.cmd[i]
      lim = ACC[i] * dt
      self.cmd[i] += max(-lim, min(d, lim))
    return list(self.cmd)

  def stop(self):
    with self.lock:
      self.held.clear()
    self.cmd = [0.0, 0.0, 0.0]


def run_control_window(tp: Teleop):
  import tkinter as tk

  root = tk.Tk()
  root.title("K1 Teleop")
  root.attributes("-topmost", True)
  root.geometry("+40+40")
  tk.Label(root, justify="left", font=("monospace", 10), text=(
    "Click here, then hold keys:\n"
    "  W/Up  forward     Shift  faster\n"
    "  A/D   strafe      Q/E, Left/Right  turn\n"
    "  Space stop        (no backward: untrained)"
  )).pack(padx=8, pady=6)

  def slider(label, key, hi):
    s = tk.Scale(root, from_=0.0, to=hi, resolution=0.05, orient="horizontal",
                 length=260, label=label,
                 command=lambda v: tp.speed.__setitem__(key, float(v)))
    s.set(tp.speed[key])
    s.pack(padx=8)

  slider("forward speed [m/s]", "vx", VX_MAX)
  slider("forward speed + Shift [m/s]", "vx_fast", VX_MAX)
  slider("strafe speed [m/s]", "vy", VY_MAX)
  slider("turn rate [rad/s]", "wz", WZ_MAX)
  status = tk.Label(root, font=("monospace", 11, "bold"), text="")
  status.pack(pady=6)

  # X11 auto-repeat sends release+press pairs while a key is held, so a
  # release only counts if no new press arrives within RELEASE_DEBOUNCE.
  RELEASE_DEBOUNCE = 0.08
  pending_release: dict[str, str] = {}

  def on_press(e):
    k = e.keysym.lower()
    if k == "space":
      tp.stop()
      return
    if k in pending_release:
      root.after_cancel(pending_release.pop(k))
    with tp.lock:
      tp.held[k] = time.time()

  def on_release(e):
    k = e.keysym.lower()

    def really_release():
      pending_release.pop(k, None)
      with tp.lock:
        tp.held.pop(k, None)

    pending_release[k] = root.after(int(RELEASE_DEBOUNCE * 1000), really_release)

  def on_focus_out(_):
    with tp.lock:
      tp.held.clear()  # don't keep walking if focus is lost mid-press

  def refresh():
    if not tp.alive:
      root.destroy()
      return
    vx, vy, wz = tp.cmd
    status.config(text=f"cmd  vx={vx:+.2f}  vy={vy:+.2f}  wz={wz:+.2f}")
    root.after(50, refresh)

  root.bind("<KeyPress>", on_press)
  root.bind("<KeyRelease>", on_release)
  root.bind("<FocusOut>", on_focus_out)
  root.protocol("WM_DELETE_WINDOW", lambda: None)  # close via the viewer
  refresh()
  root.mainloop()


class TeleopPolicy:
  """Overwrites the velocity command with the teleop command, then runs the policy."""

  def __init__(self, env: RslRlVecEnvWrapper, policy: OnnxPolicy, tp: Teleop):
    self.term = env.unwrapped.command_manager.get_term("base_velocity")
    self.policy = policy
    self.tp = tp
    self.dt = env.unwrapped.step_dt

  def __call__(self, obs):
    vx, vy, wz = self.tp.step(self.dt)
    cmd = torch.tensor([vx, vy, wz], device=self.term.vel_command_b.device)
    self.term.vel_command_b[:] = cmd
    self.term.is_standing_env[:] = False
    self.term.is_heading_env[:] = False
    # The obs passed in was built before this override; patch its command
    # slice too so the policy reacts this step instead of the next one.
    actor = obs["actor"]
    if self.cmd_slice is not None:
      actor[:, self.cmd_slice] = cmd
    return self.policy(obs)

  cmd_slice = None


def find_command_slice(env: RslRlVecEnvWrapper):
  """Locate the base_velocity command inside the 'actor' observation vector."""
  om = env.unwrapped.observation_manager
  names = om.active_terms["actor"]
  dims = om.group_obs_term_dim["actor"]
  start = 0
  for n, d in zip(names, dims):
    size = int(torch.tensor(d).prod())
    if "command" in n:
      return slice(start, start + size) if size == 3 else None
    start += size
  return None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", choices=TASKS, default="stairs")
  p.add_argument("--onnx", type=Path, default=None)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()

  task_id, onnx_path = TASKS[a.task]
  onnx_path = a.onnx or onnx_path
  if not Path(onnx_path).is_file():
    raise SystemExit(f"ONNX policy not found: {onnx_path}\nPut it in policies/ or pass --onnx.")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  cmd_cfg = env_cfg.commands["base_velocity"]
  cmd_cfg.resampling_time_range = (1e9, 1e9)  # never resample: we own the command
  cmd_cfg.rel_standing_envs = 0.0
  cmd_cfg.rel_heading_envs = 0.0
  cmd_cfg.heading_command = False
  if hasattr(cmd_cfg, "rel_spin_envs"):
    cmd_cfg.rel_spin_envs = 0.0

  env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
  env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(task_id).clip_actions)

  tp = Teleop()
  policy = TeleopPolicy(env, OnnxPolicy(onnx_path, a.device), tp)
  TeleopPolicy.cmd_slice = find_command_slice(env)
  print(f"[teleop] task={task_id}\n[teleop] policy={onnx_path}\n"
        f"[teleop] command slice in actor obs: {TeleopPolicy.cmd_slice}")

  threading.Thread(target=run_control_window, args=(tp,), daemon=True).start()
  try:
    NativeMujocoViewer(env, policy).run()
  finally:
    tp.alive = False


if __name__ == "__main__":
  main()
