"""Flat-only training config. Original K1 robot and native 80/95 observations."""
from dataclasses import asdict
import torch
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.terrains import BoxFlatTerrainCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from cyclo_mjlab_locomotion.velocity.config.k1_rev1.stairs_env_cfg import cyclo_k1_rev1_stairs_env_cfg
from source.tasks.velocity.config.k1_rev1.env_cfgs import cyclo_k1_rev1_flat_env_cfg
from run_core import initial,update,results,Schedule

EPISODE=10.

def state(env):
    if not hasattr(env,'_run_state'):
        env._run_state=initial(env.num_envs,env.device)
    return env._run_state

def reset(env,env_ids):
    for v in state(env).values():v[env_ids]=0

def physical(env):
    r=env.scene['robot'].data
    root=r.root_link_pos_w-env.scene.env_origins
    vel=r.root_link_lin_vel_w
    g=env.scene['feet_ground_contact'].data.found.reshape(env.num_envs,-1)>0
    cmd=env.command_manager.get_command('base_velocity')[:,0]
    return root,vel,r.projected_gravity_b,g,cmd

def failure(env):
    s=state(env)
    if getattr(env,'_run_stamp',-1)!=env.common_step_counter:
        env._run_failed=update(s,*physical(env),env.step_dt)
        env._run_stamp=env.common_step_counter
    return env._run_failed

def center_cost(env):
    root,vel,_,_,_=physical(env)
    return torch.nan_to_num((root[:,1]/.35).square(),nan=10.).clamp_max(10.)

def lateral_cost(env):
    r=env.scene['robot'].data
    return torch.nan_to_num((r.root_link_lin_vel_w[:,1]/.4).square(),nan=10.).clamp_max(10.)

def high_cost(env):
    z=(env.scene['robot'].data.root_link_pos_w-env.scene.env_origins)[:,2]
    return torch.nan_to_num(((z-1.0).clamp_min(0.)/.15).square(),nan=10.).clamp_max(10.)

def flight_cost(env):
    return ((state(env)['air_streak']-.16).clamp_min(0.)/.15).square().clamp_max(10.)

def metrics(env,env_ids,start,maximum,adaptive):
    s=state(env)
    if not hasattr(env,'_run_schedule'):env._run_schedule=Schedule(start,maximum)
    sch=env._run_schedule
    ids=torch.arange(env.num_envs,device=env.device)[env_ids]
    ids=ids[s['steps'][ids]>0]
    if not len(ids):return dict(target_speed=sch.speed,stage=float(sch.stage+1))
    term=env.command_manager.get_term('base_velocity')
    targets=term.command[ids,0].clone()
    terminated=env.termination_manager.terminated[ids]
    survived,ok,vx,track=results(s,ids,targets,terminated,env.max_episode_length)
    current=(targets-sch.speed).abs()<1e-4
    if adaptive:
        if sch.add(current.sum().item(),(current&ok).sum().item()):
            term.cfg.ranges.lin_vel_x=(sch.speed,sch.speed)
            print(f'[SPEED UP] stage={sch.stage+1} target={sch.speed:.2f} prev_success={sch.last_rate:.1%}',flush=True)
    mean=lambda x:x.float().mean()
    if getattr(env,'debug_run',False):
        for j,i in enumerate(ids.tolist()):
            print(f'[RUN END env={i}] target={float(targets[j]):.2f} vx={float(vx[j]):.2f} track={float(track[j]):.1%} survived={int(survived[j])} success={int(ok[j])} peak_y={float(s["peak_y"][i]):.3f} lane={int(s["lane"][i])} peak_z={float(s["peak_z"][i]):.2f} max_air={float(s["max_air"][i]):.2f}s',flush=True)
        tally=getattr(env,'_run_tally',[0,0,0]);tally[0]+=len(ids);tally[1]+=int(survived.sum());tally[2]+=int(ok.sum());env._run_tally=tally
        print(f'[TOTAL] episodes={tally[0]} survived={tally[1]} success={tally[2]}',flush=True)
    return dict(target_speed=sch.speed,stage=float(sch.stage+1),episode_target_speed=mean(targets),success_rate=mean(ok),survival_rate=mean(survived),failure_rate=mean(terminated),mean_vx=mean(vx),tracking_rate=mean(track),mean_abs_y=mean(s['y_sum'][ids]/s['measured'][ids].clamp_min(1)),mean_peak_y=mean(s['peak_y'][ids]),mean_abs_vy=mean(s['vy_sum'][ids]/s['measured'][ids].clamp_min(1)),mean_peak_root_z=mean(s['peak_z'][ids]),mean_air_fraction=mean(s['air'][ids]/s['measured'][ids].clamp_min(1)),mean_max_air_s=mean(s['max_air'][ids]),low_rate=mean(s['low'][ids]),tilt_rate=mean(s['tilt'][ids]),lane_rate=mean(s['lane'][ids]),window_success_rate=sch.last_rate)

WEIGHTS={'track_linear_velocity':6.,'lin_vel_z_l2':-1.,'flat_orientation_l2':-5.,'termination_penalty':-80.,'gait_contact_swing_tracking':.15,'run_center':-1.,'run_lateral':-1.,'run_height':-5.,'run_flight':-3.}

def make_env(start=.8,maximum=2.,play=False):
    Schedule(start,maximum) # validate speed range
    cfg=cyclo_k1_rev1_stairs_env_cfg(play=False)
    flat=cyclo_k1_rev1_flat_env_cfg(play=False)
    # Preserve trained actor/critic terms and action definitions exactly.
    cfg.scene.terrain.terrain_type='generator'
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(size=(64.,3.),num_rows=1,num_cols=4,curriculum=True,seed=7,sub_terrains={'flat':BoxFlatTerrainCfg()})
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.episode_length_s=EPISODE
    cfg.is_finite_horizon=False
    cfg.events.pop('push_robot',None)
    cfg.events['reset_base'].params['pose_range']={'x':(-.05,.05),'y':(-.035,.035),'z':(.01,.02),'yaw':(-.04,.04)}
    cfg.events['run_reset']=EventTermCfg(func=reset,mode='reset')
    cmd=UniformVelocityCommandCfg(entity_name='robot',resampling_time_range=(EPISODE+5.,EPISODE+5.),rel_standing_envs=0.,rel_heading_envs=1.,heading_command=True,heading_control_stiffness=1.,debug_vis=True,ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(start,start),lin_vel_y=(0.,0.),ang_vel_z=(-.8,.8),heading=(0.,0.)))
    cmd.init_velocity_prob=0.
    cfg.commands['base_velocity']=cmd
    # Absolute flat-ground height is appropriate here; stairs relative-foot height is not.
    cfg.rewards['base_height']=flat.rewards['base_height']
    cfg.rewards['foot_clearance']=flat.rewards['foot_clearance']
    cfg.rewards.update(run_center=RewardTermCfg(func=center_cost,weight=-1.),run_lateral=RewardTermCfg(func=lateral_cost,weight=-1.),run_height=RewardTermCfg(func=high_cost,weight=-5.),run_flight=RewardTermCfg(func=flight_cost,weight=-3.))
    for k,w in WEIGHTS.items():cfg.rewards[k].weight=w
    cfg.terminations['run_failure']=TerminationTermCfg(func=failure)
    cfg.curriculum={'running':CurriculumTermCfg(func=metrics,params={'start':start,'maximum':maximum,'adaptive':not play})}
    cfg.sim.nan_guard.enabled=True
    baseline=cyclo_k1_rev1_stairs_env_cfg(play=False)
    for key in ('actor','critic'):
        assert list(cfg.observations[key].terms)==list(baseline.observations[key].terms)
        for k in baseline.observations[key].terms:assert asdict(cfg.observations[key].terms[k])==asdict(baseline.observations[key].terms[k]),k
        if play:cfg.observations[key].enable_corruption=False
    assert list(cfg.actions)==list(baseline.actions)
    for k in cfg.actions:assert asdict(cfg.actions[k])==asdict(baseline.actions[k]),k
    print('[LAYOUT PASS] native 80/95 observations and original action mapping',flush=True)
    return cfg
