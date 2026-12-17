"""Register a separate task and use the project's official viewer."""
from dataclasses import replace
import mjlab.tasks
import source.tasks
import cyclo_mjlab_locomotion
from mjlab.tasks.registry import register_mjlab_task
from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
from source.tasks.velocity.rl import VelocityOnPolicyRunner
from cyclo_mjlab_locomotion.upstream import load_upstream_script
from jump_env import make_env

register_mjlab_task(task_id='Cyclo-Velocity-Loco-HighJumpV4-K1-Rev1-v0',env_cfg=make_env(),play_env_cfg=make_env(play=True),rl_cfg=replace(robotis_k1_ppo_runner_cfg(),experiment_name='k1_high_hurdle_jump_v4'),runner_cls=VelocityOnPolicyRunner)
if __name__=='__main__': load_upstream_script('play').main()
