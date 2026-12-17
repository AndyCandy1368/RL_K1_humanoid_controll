"""Locomotion policies: load a pretrained ONNX actor, an rsl_rl checkpoint, or
your own policy class.

[OPEN] Add whatever you need here or in your own module.

A policy is any callable ``policy(obs) -> actions``:
  obs      TensorDict; ``obs["actor"]`` is a (num_envs, 80) float tensor
  actions  (num_envs, 23) float tensor, joint position offsets (see README)
It may also define ``reset()``, which the viewer calls on an env reset.

Load your own policy from the command line with
  python scripts/run_course.py --policy my_package.my_module:make_policy
  python scripts/run_course.py --policy path/to/my_policy.py:make_policy
where ``make_policy(env, device)`` returns such a callable.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
POLICY_DIR = PROJECT_ROOT / "policies"
DEFAULT_ONNX = POLICY_DIR / "k1_stairs.onnx"

PolicyFn = Callable[[object], torch.Tensor]


class OnnxPolicy:
  """Inference policy from an exported ONNX actor (obs["actor"] -> actions)."""

  def __init__(self, path: str | Path, device: str):
    self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    self.inp = self.sess.get_inputs()[0].name
    self.out = self.sess.get_outputs()[0].name
    batch = self.sess.get_inputs()[0].shape[0]
    self.fixed_batch_1 = batch == 1
    self.device = device

  def __call__(self, obs) -> torch.Tensor:
    x = obs["actor"].detach().cpu().numpy().astype(np.float32)
    if self.fixed_batch_1:
      a = np.concatenate([self.sess.run([self.out], {self.inp: x[i:i + 1]})[0] for i in range(len(x))], 0)
    else:
      a = self.sess.run([self.out], {self.inp: x})[0]
    return torch.from_numpy(a).to(self.device)


def load_checkpoint_policy(env, path: str | Path, device: str, task_id: str | None = None) -> PolicyFn:
  """rsl_rl checkpoint (.pt) trained on ``task_id`` (default: the stairs task)."""
  from mjlab.rl import MjlabOnPolicyRunner
  from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

  from . import POLICY_TASK_ID

  task = task_id or POLICY_TASK_ID
  agent_cfg = load_rl_cfg(task)
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
  return runner.get_inference_policy(device=device)


def load_object(spec: str):
  """``"package.module:name"`` or ``"path/to/file.py:name"`` -> that object."""
  target, _, attr = spec.partition(":")
  if not attr:
    raise ValueError(f"expected 'module:name' or 'file.py:name', got {spec!r}")
  if target.endswith(".py"):
    path = Path(target).resolve()
    mod_spec = importlib.util.spec_from_file_location(path.stem, path)
    assert mod_spec is not None and mod_spec.loader is not None
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[path.stem] = module
    mod_spec.loader.exec_module(module)
  else:
    module = importlib.import_module(target)
  return getattr(module, attr)


def load_custom_policy(spec: str, env, device: str) -> PolicyFn:
  """``factory(env, device)`` named by ``spec`` (see ``load_object``)."""
  return load_object(spec)(env, device)
