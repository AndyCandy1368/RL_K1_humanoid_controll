"""K1 Rev.1 mission-race course for cyclo_mjlab / cyclo_mjlab_locomotion.

Public API (see README.md for what each part is for):
  CourseCfg, make_course_env_cfg     map and env config            [OPEN]
  CourseController, CourseState      control loop, driver input    [OPEN]
  CourseFollower, Teleop             example drivers               [OPEN]
  OnnxPolicy, load_*_policy          policy loaders                [OPEN]
  Referee, RefereeCfg, LapTimer      scoring                       [PROTECTED]
  CourseViewer                       viewer + scoreboard           [PROTECTED, extensible]
"""

from dataclasses import replace

import mjlab.tasks  # noqa: F401
import source.tasks  # noqa: F401
import cyclo_mjlab_locomotion  # noqa: F401  Registers the stairs task the course builds on.
from mjlab.tasks.registry import list_tasks, register_mjlab_task
from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
from source.tasks.velocity.rl import VelocityOnPolicyRunner

from .controller import CourseController, CourseState, Driver, summarize
from .course_cfg import CourseCfg
from .env_cfg import make_course_env_cfg
from .follower import CourseFollower
from .lap_timer import LapTimer
from .policy import DEFAULT_ONNX, OnnxPolicy, load_checkpoint_policy, load_custom_policy
from .referee import Referee, RefereeCfg
from .teleop import Teleop

TASK_ID = "Cyclo-Course-K1-Rev1-Play-v0"
POLICY_TASK_ID = "Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0"
"""Task the pretrained stairs policy was trained on (its rl config is reused)."""

if TASK_ID not in list_tasks():
  register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=make_course_env_cfg(),
    play_env_cfg=make_course_env_cfg(),
    rl_cfg=replace(robotis_k1_ppo_runner_cfg(), experiment_name="k1_velocity_stairs"),
    runner_cls=VelocityOnPolicyRunner,
  )

__all__ = [
  "TASK_ID", "POLICY_TASK_ID", "DEFAULT_ONNX",
  "CourseCfg", "make_course_env_cfg",
  "CourseController", "CourseState", "Driver", "summarize",
  "CourseFollower", "Teleop",
  "OnnxPolicy", "load_checkpoint_policy", "load_custom_policy",
  "Referee", "RefereeCfg", "LapTimer",
]
