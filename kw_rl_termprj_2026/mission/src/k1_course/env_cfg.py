"""Play/evaluation env config for the K1 mission-race course.

Built from the stairs play config of cyclo_mjlab_locomotion; only terrain,
entities (ball), sensors, commands, events, terminations and the viewer are
changed.

[OPEN] You may build your own configs on top of ``make_course_env_cfg`` (for
example extra observations or sensors for your policy). Keep the parts marked
[PROTECTED] below as they are: the referee relies on them.
"""

from __future__ import annotations

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from cyclo_mjlab_locomotion.velocity.config.k1_rev1.stairs_env_cfg import (
  cyclo_k1_rev1_stairs_env_cfg,
)

from .course_cfg import CourseCfg
from .referee import wall_contact_sensor_cfg
from .terrain import course_terrain_generator_cfg

BALL_RGBA = (0.98, 0.98, 0.98, 1.0)
BALL_PATCH_RGBA = (0.08, 0.08, 0.08, 1.0)


def ball_spec_fn(c: CourseCfg):
  def make() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_joint")
    body.add_geom(
      name="ball_geom",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=(c.ball_radius, 0.0, 0.0),
      mass=c.ball_mass,
      typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL,  # hollow ball
      condim=6,
      friction=(0.8, 0.005, 0.0001),
      rgba=BALL_RGBA,
    )
    # Visual-only dark patches so ball spin is visible.
    for i, (x, y, z) in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
      r = c.ball_radius * 0.82
      body.add_geom(
        name=f"ball_patch_{i}",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(c.ball_radius * 0.3, 0.0, 0.0),
        pos=(x * r, y * r, z * r),
        contype=0,
        conaffinity=0,
        mass=0.0,
        density=0.0,
        rgba=BALL_PATCH_RGBA,
      )
    return spec

  return make


def make_course_env_cfg(
  course: CourseCfg | None = None,
  num_envs: int = 1,
  spawn_noise: float = 0.0,
  terminate_on_fall: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Course env config.

  terminate_on_fall: keep the ``fell_over`` termination (the env resets when
    the robot tips over). Off by default so a fallen robot stays where it is
    and can be respawned there with R.
  """
  c = course or CourseCfg()
  cfg = cyclo_k1_rev1_stairs_env_cfg(play=True)
  cfg.scene.num_envs = num_envs

  # Terrain: the course as one fixed sub-terrain; spawn = course (0, 0).
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = course_terrain_generator_cfg(c)
  cfg.scene.terrain.max_init_terrain_level = None
  cfg.events.pop("randomize_terrain", None)

  # Robot spawn: course (0, 0), facing +x. Optional noise for repeated runs.
  n = spawn_noise
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-n, n),
    "y": (-n, n),
    "z": (0.0, 0.0),
    "yaw": (-2 * n, 2 * n),
  }

  # Ball: free body, reset to its start spot every episode.
  bx, by, bz = c.ball_pos
  cfg.scene.entities["ball"] = EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(bx, by, bz)),
    spec_fn=ball_spec_fn(c),
  )
  cfg.events["reset_ball"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={"pose_range": {}, "asset_cfg": SceneEntityCfg("ball")},
  )

  # [PROTECTED] Wall-contact sensor used by the referee to count wall hits.
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (wall_contact_sensor_cfg(cfg.decimation),)

  # [PROTECTED] The run is timed by the lap timer, not by episode time-outs.
  cfg.terminations.pop("time_out", None)
  if not terminate_on_fall:
    cfg.terminations.pop("fell_over", None)
  cfg.episode_length_s = 1.0e6

  # Commands are written by the course controller every step.
  cmd = cfg.commands["base_velocity"]
  cmd.resampling_time_range = (1.0e9, 1.0e9)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.heading_command = False
  if hasattr(cmd, "rel_spin_envs"):
    cmd.rel_spin_envs = 0.0

  # Walls, ball and rocks add contacts; give the solver more room.
  cfg.sim.njmax = max(cfg.sim.njmax or 0, 800)

  # Follow camera from above so the 1.5 m walls don't hide the robot.
  cfg.viewer.distance = 4.2
  cfg.viewer.elevation = -45.0
  cfg.viewer.azimuth = 200.0
  return cfg
