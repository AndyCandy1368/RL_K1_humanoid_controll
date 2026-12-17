"""Exact V4 geometry and original walking configuration checks."""
from dataclasses import asdict
from pathlib import Path
import torch
import mujoco
from cyclo_mjlab_locomotion.velocity.config.k1_rev1.stairs_env_cfg import cyclo_k1_rev1_stairs_env_cfg
from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
from source.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.rl import RslRlVecEnvWrapper
from source.assets.robots import K1_REV1_FOOT_SITE_NAMES
from mjlab.managers.scene_entity_config import SceneEntityCfg
from jump_env import make_env as make_jump_env, shapes


def check_layout(cfg):
    base=cyclo_k1_rev1_stairs_env_cfg(play=False)
    assert list(cfg.actions)==list(base.actions), 'Action names/order mismatch'
    for k in base.actions:
        assert asdict(cfg.actions[k])==asdict(base.actions[k]),f'Action config mismatch: {k}'
    for group in ('actor','critic'):
        orig=base.observations[group].terms; curr=cfg.observations[group].terms
        assert list(curr)==list(orig)+['hurdle_geometry'],f'{group} layout mismatch'
        for k in orig: assert asdict(curr[k])==asdict(orig[k]),f'{group} term mismatch: {k}'
    print('[LAYOUT PASS] native walking observation order / action scale / offset match V4',flush=True)
    return base


def model_signature(env):
    m=env.sim.mj_model; term=env.action_manager.get_term('joint_pos')
    free=[i for i in range(m.njnt) if int(m.jnt_type[i])==int(mujoco.mjtJoint.mjJNT_FREE)]
    assert len(free)==1 and m.nu==23 and m.nq==30 and m.nv==29, f'Unexpected robot state layout nq={m.nq}, nv={m.nv}, nu={m.nu}'
    names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
    act=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_ACTUATOR,i) for i in range(m.nu)]
    r=env.scene['robot'].data
    def vals(x): return x[0].detach().cpu().tolist() if isinstance(x,torch.Tensor) else float(x)
    return dict(nq=int(m.nq),nv=int(m.nv),nu=int(m.nu),free_adr=int(m.jnt_qposadr[free[0]]),
                joints=names,actuators=act,action_names=list(term.target_names),
                scale=vals(term.scale),offset=vals(term.offset),step_dt=float(env.step_dt),
                foot_sites=list(K1_REV1_FOOT_SITE_NAMES))


def state_tensors(env):
    r=env.scene['robot'].data; d=r.data; am=env.action_manager
    return dict(qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl,target=r.joint_pos_target,
        bias=r.encoder_bias,action=am.action,prev_action=am.prev_action,prev_prev_action=am.prev_prev_action)


def foot_cfg(env):
    c=SceneEntityCfg('robot',site_names=K1_REV1_FOOT_SITE_NAMES,preserve_order=True)
    c.resolve(env.scene)
    return c


def ground(env): return (env.scene['jump_feet'].data.found.reshape(env.num_envs,2,9)>0).any(2)


def build_runner(env,seed=7,log=None,iterations=1500,lr=.0001):
    cfg=robotis_k1_ppo_runner_cfg(); cfg.seed=seed; cfg.max_iterations=iterations
    cfg.experiment_name='k1_high_hurdle_jump_v6'; cfg.algorithm.learning_rate=lr; cfg.save_interval=50
    wrapped=RslRlVecEnvWrapper(env,clip_actions=cfg.clip_actions)
    runner=VelocityOnPolicyRunner(wrapped,asdict(cfg),None if log is None else str(log),env.device)
    return wrapped,runner,cfg


def read_actor(path):
    return torch.load(Path(path).expanduser().resolve(strict=True),map_location='cpu',weights_only=False)['actor_state_dict']
