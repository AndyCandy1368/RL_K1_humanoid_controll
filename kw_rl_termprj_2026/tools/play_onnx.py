"""Play a pretrained ONNX locomotion policy (policies/) on its training
terrain, without the course. Useful to check a policy before the course.

Examples:
  python tools/play_onnx.py                       # stairs, native viewer
  python tools/play_onnx.py --task flat           # flat-ground (A123) policy
  python tools/play_onnx.py --viewer viser        # web viewer (http://localhost:8080)
  python tools/play_onnx.py --headless-steps 1000 --num-envs 16   # no viewer, print stats
"""

import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401
import source.tasks  # noqa: F401
import cyclo_mjlab_locomotion  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

POLICIES = Path(__file__).resolve().parents[1] / "policies"
TASKS = {
  "stairs": ("Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0",
             POLICIES / "k1_stairs.onnx"),
  "flat": ("Cyclo-Velocity-Loco-A123-K1-Rev1-v0",
           POLICIES / "k1_flat.onnx"),
}


class OnnxPolicy:
  """Callable matching rsl_rl's inference policy: obs TensorDict -> actions."""

  def __init__(self, path: Path, device: str):
    providers = ["CPUExecutionProvider"]
    self.sess = ort.InferenceSession(str(path), providers=providers)
    self.in_name = self.sess.get_inputs()[0].name
    self.out_name = self.sess.get_outputs()[0].name
    self.device = device

  def __call__(self, obs) -> torch.Tensor:
    x = obs["actor"].detach().cpu().numpy().astype(np.float32)
    # The exported graph has a fixed batch of 1, so run row by row.
    acts = [self.sess.run([self.out_name], {self.in_name: x[i:i + 1]})[0] for i in range(len(x))]
    return torch.from_numpy(np.concatenate(acts, 0)).to(self.device)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", choices=TASKS, default="stairs")
  p.add_argument("--onnx", type=Path, default=None, help="override policy file")
  p.add_argument("--num-envs", type=int, default=1)
  p.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
  p.add_argument("--headless-steps", type=int, default=0,
                 help="run N policy steps without a viewer and print stats")
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  a = p.parse_args()

  task_id, onnx_path = TASKS[a.task]
  onnx_path = a.onnx or onnx_path
  if not Path(onnx_path).is_file():
    raise SystemExit(f"ONNX policy not found: {onnx_path}\nPut it in policies/ or pass --onnx.")
  print(f"[play_onnx] task={task_id}\n[play_onnx] policy={onnx_path}")

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = a.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
  env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(task_id).clip_actions)
  policy = OnnxPolicy(onnx_path, a.device)

  if a.headless_steps > 0:
    robot = env.unwrapped.scene["robot"]
    start = robot.data.root_link_pos_w[:, :2].clone()
    obs = env.get_observations()
    falls = timeouts = 0
    min_h = float("inf")
    with torch.inference_mode():
      for _ in range(a.headless_steps):
        obs, _, dones, extras = env.step(policy(obs))
        to = extras.get("time_outs", torch.zeros_like(dones)).bool()
        falls += int((dones.bool() & ~to).sum())
        timeouts += int((dones.bool() & to).sum())
        min_h = min(min_h, float(robot.data.root_link_pos_w[:, 2].min()))
    dist = (robot.data.root_link_pos_w[:, :2] - start).norm(dim=1)
    print(f"[play_onnx] steps={a.headless_steps} envs={a.num_envs} "
          f"falls(non-timeout terminations)={falls} timeouts={timeouts} "
          f"min_base_z={min_h:.3f} mean_xy_displacement={dist.mean():.2f} m")
    return

  viewer = a.viewer
  if viewer == "auto":
    viewer = "native" if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") else "viser"
  (NativeMujocoViewer if viewer == "native" else ViserPlayViewer)(env, policy).run()


if __name__ == "__main__":
  main()
