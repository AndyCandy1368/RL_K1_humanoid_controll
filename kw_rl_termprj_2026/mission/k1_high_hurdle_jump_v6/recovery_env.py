"""Recovery-only env: restore full captured state after manager resets.
Keeps V4 robot/terrain/contact model, not the V4 jump rewards or state machine.
"""
import copy
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from jump_env import geometry,shapes
from shared import make_jump_env,check_layout,model_signature,state_tensors,foot_cfg,ground
from recovery_core import initial_state,phase_features,transition


def state(env):
    if not hasattr(env,'_recovery_state'):
        env._recovery_state=initial_state(env.num_envs,env.device)
        env._rec_stamp=-1
    return env._recovery_state


def gait_phase(env,cycle_time_s,command_name,motion_threshold=.1):
    # Identical convention to the original 0.6 s gait, but preserve elapsed
    # time at the handoff rather than restarting the phase at zero.
    cmd=env.command_manager.get_command(command_name)
    moving=(cmd[:,:2].norm(dim=1)+cmd[:,2].abs())>motion_threshold
    return phase_features(state(env)['phase_offset'],env.episode_length_buf,env.step_dt,cycle_time_s)*moving[:,None]


def extra_obs(env):
    r=env.scene['robot'].data
    y=r.root_link_pos_w[:,1]-env.scene.env_origins[:,1]
    # 80 original features + 6 recovery features. These are NOT V4's hurdle features.
    return torch.cat((r.root_link_lin_vel_w,y[:,None],ground(env).float()),1)


def update(env):
    s=state(env)
    if env._rec_stamp==env.common_step_counter:return s
    if not hasattr(env,'_rec_feet'):env._rec_feet=foot_cfg(env)
    root,feet,r=geometry(env,env._rec_feet);bottom,lo,_=shapes(env)
    hit=env.scene['jump_hurdle'].hit_history.any(1)
    s.update(transition(s,root,feet,bottom,lo,ground(env),hit,r.projected_gravity_b,
        r.root_link_lin_vel_w,r.root_link_ang_vel_b,r.heading_w,env.step_dt))
    env._rec_stamp=env.common_step_counter
    return s


def reward(env,key):return update(env)[key]
def failure(env):return update(env)['failure']
def success(env):return update(env)['success']


def metrics(env,env_ids):
    s=state(env);ids=torch.arange(env.num_envs,device=env.device)[env_ids];valid=env.episode_length_buf[ids]>0
    count=valid.sum().clamp_min(1)
    def mean(k):return (s[k][ids].float()*valid).sum()/count
    def step_mean(k):return (s[k][ids]*valid).sum()/(s['steps'][ids]*valid).sum().clamp_min(1)
    if getattr(env,'debug_recovery',False):
        for i in ids[valid].tolist():
            why=','.join(k for k in ('low','tilt_failure','root_lane','foot_lane','collision') if bool(s[k][i])) or ('none' if bool(s['success'][i]) else 'timeout/other')
            print(f'[END env={i}] success={int(s["success"][i])} reason={why} walk={float(s["best_steps"][i])*env.step_dt:.3f}s distance={float(s["best_distance"][i]):.3f}m alt={int(s["best_alt"][i])} mean_vx={float(s["sum_vx"][i]/s["steps"][i].clamp_min(1)):.3f} min_z={float(s["min_z"][i]):.3f}',flush=True)
    return dict(success_rate=mean('success'),failure_rate=mean('failure'),ready_rate=mean('ready'),
        mean_walk_hold_s=mean('best_steps')*env.step_dt,mean_walk_distance=mean('best_distance'),
        mean_alternations=mean('best_alt'),mean_shaping_alternations=mean('shaping_alt'),
        mean_vx=step_mean('sum_vx'),mean_abs_vy=step_mean('sum_abs_vy'),mean_abs_y=step_mean('sum_abs_y'),
        mean_speed_tracking=step_mean('sum_track'),mean_gait_agreement=step_mean('sum_phase'),
        root_lane_failure_rate=mean('root_lane'),foot_lane_failure_rate=mean('foot_lane'),
        low_failure_rate=mean('low'),tilt_failure_rate=mean('tilt_failure'),collision_rate=mean('collision'),
        mean_peak_foot_height=mean('peak_foot'),mean_min_z=mean('min_z'),
        timeout_rate=((~s['success'][ids]&~s['failure'][ids])&valid).sum().float()/count)


def make_env(play=False):
    cfg=make_jump_env(play=play,fixed_height=.35);base=check_layout(cfg)
    cfg.events.pop('jump_reset',None)
    # Keep original physical randomization, joint controls and 35 cm terrain.
    cfg.commands['base_velocity'].init_velocity_prob=0.
    cfg.episode_length_s=6.;cfg.curriculum={'recovery':CurriculumTermCfg(func=metrics)}
    for group in ('actor','critic'):
        terms=copy.deepcopy(cfg.observations[group].terms)
        terms.pop('hurdle_geometry');terms['gait_phase'].func=gait_phase
        terms['recovery_features']=ObservationTermCfg(func=extra_obs)
        cfg.observations[group].terms=terms
        if play:cfg.observations[group].enable_corruption=False
    cfg.terminations={k:v for k,v in cfg.terminations.items() if k=='time_out'}
    cfg.terminations.update(recovery_failure=TerminationTermCfg(func=failure),recovery_success=TerminationTermCfg(func=success))
    # Restore useful original locomotion regularizers; not jump/airtime rewards.
    keep=('dof_pos_limits','action_rate_l2','dof_acc_l2','dof_torques_l2','foot_slip',
        'joint_deviation_hip','joint_deviation_arms','joint_deviation_shoulder_pitch',
        'joint_deviation_elbow','joint_deviation_arm_lateral','joint_deviation_torso','self_collisions')
    cfg.rewards={k:copy.deepcopy(v) for k,v in base.rewards.items() if k in keep}
    weights=dict(speed=5.,center=4.,heading=3.,height=3.,upright=2.,lateral_speed=-4.,overspeed=-3.,
        foot_placement=4.,foot_lane_cost=-4.,foot_excess=-3.,held_leg=-3.,spin=-2.,vertical=-1.,
        collapse=-8.,gait=3.,alternating_event=1.25,walk_progress=.08,finish=30.,fall=-10.)
    for k,w in weights.items():cfg.rewards['recovery_'+k]=RewardTermCfg(func=reward,weight=w,params={'key':k})
    return cfg


class RecoveryEnv(ManagerBasedRlEnv):
    def __init__(self,cfg,device,bank,split='train',debug=False):
        self.debug_recovery=debug
        super().__init__(cfg=cfg,device=device)
        sig=model_signature(self)
        if sig!=bank['signature']:raise RuntimeError(f'RSI robot/action layout mismatch\ncurrent={sig}\nsaved={bank["signature"]}')
        self.rsi_bank={k:v.to(device) for k,v in bank.items() if isinstance(v,torch.Tensor) and not k.startswith('audit_')}
        self.rsi_start,self.rsi_end=(0,bank['train_count']) if split=='train' else (bank['train_count'],len(bank['qpos']))
        assert self.rsi_end>self.rsi_start
        self.rsi_index=torch.zeros(self.num_envs,dtype=torch.long,device=device)
        self.free_adr=sig['free_adr']

    def _reset_idx(self,env_ids=None):
        # mjlab resets action history and command manager AFTER reset events.
        # Restore RSI only AFTER the complete upstream reset has finished.
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        super()._reset_idx(env_ids)
        if not hasattr(self,'rsi_bank'):return
        ids=env_ids;bank=self.rsi_bank
        idx=torch.randint(self.rsi_start,self.rsi_end,(len(ids),),device=self.device)
        self.rsi_index[ids]=idx
        r=self.scene['robot'].data;d=r.data;am=self.action_manager
        q=bank['qpos'][idx].clone();q[:,self.free_adr:self.free_adr+3]+=self.scene.env_origins[ids]
        d.qpos[ids]=q;d.qvel[ids]=bank['qvel'][idx]
        r.encoder_bias[ids]=bank['bias'][idx];r.joint_pos_target[ids]=bank['target'][idx]
        am.action[ids]=bank['action'][idx];am.prev_action[ids]=bank['prev_action'][idx];am.prev_prev_action[ids]=bank['prev_prev_action'][idx]
        term=am.get_term('joint_pos');term.raw_action[ids]=bank['action'][idx]
        # Processed target restored for completeness; next PPO step overwrites it normally.
        term._processed_actions[ids]=bank['target'][idx][:,term.target_ids]+r.encoder_bias[ids][:,term.target_ids]
        # Keep the command exactly as observed at capture on the first action.
        # Subsequent upstream compute() maintains the fixed target heading of zero.
        self.command_manager.get_command('base_velocity')[ids]=bank['actor_obs'][idx,6:9]
        s=state(self)
        for k,v in initial_state(len(ids),self.device).items():s[k][ids]=v
        s['phase_offset'][ids]=bank['phase_offset'][idx];s['initial_vx'][ids]=bank['velocity'][idx,0]
        s['prev_ground'][ids]=bank['ground'][idx];s['last_ground_x'][ids]=bank['foot_x'][idx]
        s['min_z'][ids]=bank['root'][idx,2]
        self._rec_stamp=-1


def validate_reset(env):
    """Check exact restoration through actual env.reset, not static hand pose tests."""
    obs,_=env.reset();b=env.rsi_bank;idx=env.rsi_index;d=state_tensors(env);q=d['qpos'].clone()
    q[:,env.free_adr:env.free_adr+3]-=env.scene.env_origins
    errors={k:float((v-b[k][idx]).abs().max()) for k,v in [('qpos',q),('qvel',d['qvel']),('action',d['action']),('target',d['target'])]}
    actor=obs['actor'];assert actor.shape[-1]==86 and obs['critic'].shape[-1]==101
    # The gait and action obs may include no random noise in any mode.
    errors['gait']=float((actor[:,9:11]-b['actor_obs'][idx,9:11]).abs().max())
    errors['last_action']=float((actor[:,57:80]-b['actor_obs'][idx,57:80]).abs().max())
    errors['command']=float((actor[:,6:9]-b['actor_obs'][idx,6:9]).abs().max())
    ctrl_delta=float((d['ctrl']-b['ctrl'][idx]).abs().max())
    if any(v>2e-4 for v in errors.values()):raise RuntimeError(f'RSI reset mismatch: {errors}')
    r=env.scene['robot'].data;root=r.root_link_pos_w-env.scene.env_origins
    g=ground(env);zerr=float((root-b['root'][idx]).abs().max())
    if zerr>.02:raise RuntimeError(f'RSI derived root state mismatch {zerr}')
    finite=torch.isfinite(actor).all()&torch.isfinite(obs['critic']).all()
    if not bool(finite):raise RuntimeError('Nonfinite observation after RSI reset')
    # Geometry/contact agreement is diagnostic: solver history and independently
    # randomized friction/COM can change near-zero contacts at restoration.
    print(f'[RSI RESET PASS] n={env.num_envs} errors={errors} root_error={zerr:.6f} ctrl_delta={ctrl_delta:.6f} vx={float(r.root_link_lin_vel_w[:,0].mean()):.3f} grounded={float(g.any(1).float().mean()):.3f} contact_agreement={float((g==b["ground"][idx]).float().mean()):.3f}',flush=True)
    if not bool((root[:,2]>.55).all()):raise RuntimeError('Invalid restored pelvis height')
    if float(g.any(1).float().mean())<.5:raise RuntimeError('Most restored states lack ground contact; check sensor refresh')
    return obs
