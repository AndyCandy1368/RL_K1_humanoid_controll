"""Single-hurdle independent training terrain; official evaluation files unchanged."""
from dataclasses import dataclass
import os
import numpy as np
import mujoco
import torch
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput, TerrainGeneratorCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sensor.contact_sensor import ContactSensor
from source.assets.robots import K1_REV1_FOOT_SITE_NAMES, K1_REV1_FOOT_COLLISION_GEOM_NAMES
from cyclo_mjlab_locomotion.velocity.config.k1_rev1.stairs_env_cfg import cyclo_k1_rev1_stairs_env_cfg
from jump_core import HEIGHTS,TARGET_LEVEL,THICKNESS,CENTER,LANE_HALF,features,geom_extents,transition,walking_state

@dataclass(kw_only=True)
class JumpTerrain(SubTerrainCfg):
    fixed_height: float | None = None
    def function(self,difficulty,spec,rng):
        flat=terrain_gen.BoxFlatTerrainCfg(size=self.size).function(difficulty,spec,rng)
        level=min(len(HEIGHTS)-1,max(0,int(difficulty*len(HEIGHTS))))
        h=self.fixed_height if self.fixed_height is not None else HEIGHTS[level]
        g=spec.body('terrain').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(float(flat.origin[0])+CENTER,float(flat.origin[1]),h/2),
            size=(THICKNESS/2,LANE_HALF,h/2),rgba=(.85,.12,.12,1),friction=(.8,.005,.0001))
        return TerrainOutput(origin=np.asarray(flat.origin),geometries=list(flat.geometries)+[TerrainGeometry(geom=g)])

class JumpContactSensor(ContactSensor):
    def edit_spec(self,scene_spec,entities):
        geoms=[g for g in scene_spec.body('terrain').geoms if g.type==mujoco.mjtGeom.mjGEOM_BOX and np.allclose(np.asarray(g.size)[:2],[THICKNESS/2,LANE_HALF]) and any(np.isclose(g.size[2],h/2) for h in HEIGHTS)]
        if len(geoms)!=len(self.cfg.primary.pattern): raise RuntimeError(f'Expected {len(self.cfg.primary.pattern)} hurdles, got {len(geoms)}')
        for i,g in enumerate(geoms): g.name=f'jump_hurdle_{i}'
        super().edit_spec(scene_spec,entities)
    def initialize(self,mj_model,model,data,device):
        super().initialize(mj_model,model,data,device)
        self.hit_history=torch.zeros((data.time.shape[0],self.cfg.substeps),dtype=torch.bool,device=device)
    def update(self,dt):
        super().update(dt)
        found=self._extract_sensor_data().found
        self.hit_history=torch.cat((self.hit_history[:,1:],(found>0).any(1,keepdim=True)),1)
    def reset(self,env_ids=None):
        super().reset(env_ids)
        self.hit_history[slice(None) if env_ids is None else env_ids]=False

@dataclass
class JumpContactCfg(ContactSensorCfg):
    substeps: int=4
    def build(self): return JumpContactSensor(self)

def height_of(env):
    sub=env.scene.terrain.cfg.terrain_generator.sub_terrains['jump']
    if sub.fixed_height is not None: return torch.full((env.num_envs,),sub.fixed_height,device=env.device)
    return torch.tensor(HEIGHTS,device=env.device)[env.scene.terrain.terrain_levels]

def geometry(env,asset_cfg):
    r=env.scene['robot'].data; o=env.scene.env_origins
    return r.root_link_pos_w-o,r.site_pos_w[:,asset_cfg.site_ids]-o[:,None,:],r

def shapes(env):
    r=env.scene['robot'].data
    if not hasattr(env,'_jump_geoms'):
        m=env.sim.mj_model
        ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+n) for n in K1_REV1_FOOT_COLLISION_GEOM_NAMES]
        assert len(ids)==18 and min(ids)>=0
        env._jump_geoms=(torch.tensor(ids,device=env.device),torch.tensor(m.geom_size[ids],device=env.device,dtype=torch.float32),torch.tensor(m.geom_type[ids],device=env.device),torch.tensor(m.geom_rbound[ids],device=env.device,dtype=torch.float32))
    ids,size,types,rb=env._jump_geoms
    pos=r.data.geom_xpos[:,ids]-env.scene.env_origins[:,None,:]
    rot=r.data.geom_xmat[:,ids].reshape(-1,18,3,3)
    ext=geom_extents(rot,size,types,rb)
    bottom=(pos[...,2]-ext[...,1]).reshape(-1,2,9).amin(2)
    lo=(pos[...,0]-ext[...,0]).reshape(-1,2,9).amin(2)
    hi=(pos[...,0]+ext[...,0]).reshape(-1,2,9).amax(2)
    return bottom,lo,hi

def obs(env,asset_cfg):
    root,feet,r=geometry(env,asset_cfg)
    return features(root,feet,r.heading_w,height_of(env))

def state(env):
    if not hasattr(env,'_jump_state'):
        n=env.num_envs; d=env.device
        def z(*shape,dtype=torch.float32): return torch.zeros((n,*shape),device=d,dtype=dtype)
        env._jump_state=dict(phase=z(dtype=torch.long),collision=z(dtype=torch.bool),flight_steps=z(dtype=torch.long),max_flight=z(dtype=torch.long),takeoff=z(dtype=torch.bool),clear_seen=z(2,dtype=torch.bool),crossed=z(dtype=torch.bool),landed=z(dtype=torch.bool),hold=z(dtype=torch.long),success=z(dtype=torch.bool),failure=z(dtype=torch.bool),peak_height=z(),max_hold=z(dtype=torch.long),landing_tilt=z(),landing_vz=z(),min_landing_z=z(),low_failure=z(dtype=torch.bool),stamp=-1)
        env._jump_state.update(walking_state(n,d))
    return env._jump_state

def reset(env,env_ids):
    s=state(env)
    for k in ('phase','collision','flight_steps','max_flight','takeoff','clear_seen','crossed','landed','hold','success','failure','peak_height','max_hold','landing_tilt','landing_vz','min_landing_z','low_failure',*walking_state(0,env.device).keys()): s[k][env_ids]=0

def update(env,asset_cfg):
    s=state(env)
    if s['stamp']==env.common_step_counter: return s
    root,feet,r=geometry(env,asset_cfg); bottom,lo,hi=shapes(env)
    ground=(env.scene['jump_feet'].data.found.reshape(env.num_envs,2,9)>0).any(2)
    hit=env.scene['jump_hurdle'].hit_history.any(1)
    result=transition(s,root,feet,bottom,lo,hi,ground,hit,r.projected_gravity_b,r.root_link_lin_vel_w,r.root_link_ang_vel_b,height_of(env),env.step_dt)
    s.update(result); s['stamp']=env.common_step_counter
    return s

def reward(env,asset_cfg,key):
    s=update(env,asset_cfg); v=s[key]
    if key!='fall': v=torch.where(s['failure'],0.,v)
    return torch.nan_to_num(v,nan=0.,posinf=0.,neginf=0.)
def failure(env,asset_cfg): return update(env,asset_cfg)['failure']
def success(env,asset_cfg): return update(env,asset_cfg)['success']
def lateral(env): return (env.scene['robot'].data.root_link_pos_w[:,1]-env.scene.env_origins[:,1]).square()

def metrics(env,env_ids):
    s=state(env); t=env.scene.terrain; ids=torch.arange(env.num_envs,device=env.device)[env_ids]
    valid=env.episode_length_buf[ids]>0; levels=t.terrain_levels[ids].clone(); ok=s['success'][ids]
    count=valid.sum().clamp_min(1)
    def rate(k): return (s[k][ids]&valid).sum().float()/count
    heights=height_of(env)[ids]
    target=valid&torch.isclose(heights,torch.full_like(heights,HEIGHTS[-1]))
    landed=valid&s['landed'][ids]
    crossed=valid&s['crossed'][ids]
    def conditional_mean(key,mask): return (s[key][ids]*mask).sum()/mask.sum().clamp_min(1)
    if t.cfg.terrain_generator.sub_terrains['jump'].fixed_height is None:
        t.update_env_origins(ids,valid&ok&(levels<TARGET_LEVEL),valid&~ok&(levels>0))
    return dict(both_touch_rate=(s['touched'][ids].all(1)&valid).sum().float()/count,walk_ready_rate=rate('walk_ready'),mean_walk_hold_s=conditional_mean('best_walk_steps',landed)*env.step_dt,mean_walk_distance=conditional_mean('best_walk_distance',landed),mean_alternations=conditional_mean('best_alternations',landed),mean_post_foot_height=conditional_mean('max_post_foot',landed),takeoff_rate=rate('takeoff'),cross_rate=rate('crossed'),landing_rate=rate('landed'),success_rate=rate('success'),failure_rate=rate('failure'),collision_rate=rate('collision'),mean_flight_s=(s['max_flight'][ids]*valid).sum()*env.step_dt/count,max_both_feet_height=(s['peak_height'][ids]*valid).sum()/count,mean_height_cm=height_of(env).mean()*100,target_share=torch.isclose(height_of(env),torch.full((env.num_envs,),HEIGHTS[-1],device=env.device)).float().mean(),target_success_rate=(ok&target).sum().float()/target.sum().clamp_min(1),target_episode_count=target.sum().float(),post_cross_failure_rate=(crossed&s['failure'][ids]).sum().float()/crossed.sum().clamp_min(1),mean_recovery_hold_s=conditional_mean('max_hold',landed)*env.step_dt,mean_landing_tilt_deg=conditional_mean('landing_tilt',landed),mean_landing_vz=conditional_mean('landing_vz',landed),mean_min_landing_z=conditional_mean('min_landing_z',landed),low_failure_rate=rate('low_failure'),post_land_low_rate=(landed&s['low_failure'][ids]).sum().float()/landed.sum().clamp_min(1),timeout_rate=(valid&~ok&~s['failure'][ids]).sum().float()/count)

def make_env(play=False,fixed_height=None):
    cfg=cyclo_k1_rev1_stairs_env_cfg(play=False)
    # Environment variable affects viewer only; default 5 cm for first checkpoint.
    fixed=float(os.getenv('JUMP_HEIGHT','0.35')) if play else fixed_height
    if fixed is not None and not any(abs(fixed-h)<1e-6 for h in HEIGHTS): raise ValueError('JUMP_HEIGHT must be a curriculum height')
    cfg.scene.terrain.terrain_type='generator'
    rows=1 if fixed is not None else len(HEIGHTS)
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(size=(12.,2.5),num_rows=rows,num_cols=4,curriculum=True,seed=7,sub_terrains={'jump':JumpTerrain(fixed_height=fixed)})
    cfg.scene.terrain.max_init_terrain_level=0
    names=tuple(f'jump_hurdle_{i}' for i in range(rows*4))
    cfg.scene.sensors=tuple(cfg.scene.sensors or ())+(JumpContactCfg(name='jump_hurdle',primary=ContactMatch(mode='geom',pattern=names),secondary=ContactMatch(mode='subtree',entity='robot',pattern='pelvis'),fields=('found',),reduce='none',num_slots=1,substeps=cfg.decimation),ContactSensorCfg(name='jump_feet',primary=ContactMatch(mode='geom',pattern=tuple('robot/'+n for n in K1_REV1_FOOT_COLLISION_GEOM_NAMES)),secondary=ContactMatch(mode='body',pattern='terrain'),fields=('found',),reduce='none',num_slots=1))
    cfg.episode_length_s=10.; cfg.is_finite_horizon=True; cfg.scale_rewards_by_dt=True
    cfg.events.pop('push_robot',None)
    cfg.events['reset_base'].params['pose_range']={'x':(-.07,.07),'y':(-.035,.035),'z':(.01,.02),'yaw':(-.05,.05)}
    cfg.events['jump_reset']=EventTermCfg(func=reset,mode='reset')
    cfg.commands['base_velocity']=UniformVelocityCommandCfg(entity_name='robot',resampling_time_range=(10.,10.),rel_standing_envs=0.,rel_heading_envs=1.,heading_command=True,heading_control_stiffness=1.,debug_vis=True,ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(.65,.65),lin_vel_y=(0.,0.),ang_vel_z=(-.8,.8),heading=(0.,0.)))
    feet=lambda:SceneEntityCfg('robot',site_names=K1_REV1_FOOT_SITE_NAMES,preserve_order=True)
    for group in ('actor','critic'):
        cfg.observations[group].terms['hurdle_geometry']=ObservationTermCfg(func=obs,params={'asset_cfg':feet()})
        if play: cfg.observations[group].enable_corruption=False
    cfg.curriculum={} if play else {'jump':CurriculumTermCfg(func=metrics)}
    cfg.terminations.pop('fell_over',None)
    cfg.terminations['jump_failure']=TerminationTermCfg(func=failure,params={'asset_cfg':feet()})
    cfg.terminations['jump_success']=TerminationTermCfg(func=success,params={'asset_cfg':feet()})
    # Remove gait, vertical-speed and fixed-height constraints; retain regularizers.
    cfg.rewards={k:v for k,v in cfg.rewards.items() if k in ('dof_pos_limits','action_rate_l2','joint_pos_limits','joint_limit','joint_pos_limit')}
    cfg.rewards['jump_lateral']=RewardTermCfg(func=lateral,weight=-2.)
    for key,w in [('approach',1.),('progress',.5),('launch',.3),('lift',1.),('clearance',5.),('peak_gain',.2),('event',1.),('flight_posture',2.),('excess_height',-5.),('landing_ready',5.),('landing_impact',-2.),('recovery',10.),('recovery_progress',.20),('collapse',-12.),('sinking',-6.),('support_height',4.),('post_cross_spin',-2.),('post_cross_tilt',-3.),('post_land_vertical',-1.),('foot_asymmetry',-4.),('foot_excess',-5.),('held_leg',-4.),('post_foot_lane',-2.),('both_touch_event',5.),('alternate_event',1.25),('walk_tracking',3.),('walk_time',-2.),('walk_progress',.12),('finish',30.),('fall',-6.)]:
        cfg.rewards['jump_'+key]=RewardTermCfg(func=reward,weight=w,params={'asset_cfg':feet(),'key':key})
    cfg.sim.nan_guard.enabled=True
    return cfg

def validate_contact_sensor(env):
    """CPU check on a separate MjData: floor-only vs forced hurdle overlap.
    Does not mutate training states, model, or checkpoints.
    """
    m=env.sim.mj_model
    d=mujoco.MjData(m)
    if m.nkey: mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    h=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'jump_hurdle_0')
    f=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+K1_REV1_FOOT_COLLISION_GEOM_NAMES[0])
    sensor=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SENSOR,'jump_hurdle_jump_hurdle_0_found')
    free=np.flatnonzero(m.jnt_type==int(mujoco.mjtJoint.mjJNT_FREE))
    if min(h,f,sensor)<0 or len(free)!=1: raise RuntimeError('Hurdle contact preflight: names/free joint not found')
    adr=int(m.jnt_qposadr[free[0]])
    center=d.geom_xpos[h].copy(); start=d.qpos.copy()
    def place_foot(target):
        d.qpos[:]=start; d.qvel[:]=0
        mujoco.mj_forward(m,d)
        d.qpos[adr:adr+3]+=target-d.geom_xpos[f]
        mujoco.mj_forward(m,d)
        return float(d.sensordata[int(m.sensor_adr[sensor])])
    # Verify the foot sensor independently: floor overlap vs feet in the air.
    foot_sensors=[int(m.sensor_adr[i]) for i in range(m.nsensor)
        if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_SENSOR,i) or '').startswith('jump_feet_')]
    if len(foot_sensors)!=18: raise RuntimeError(f'Expected 18 foot sensors, found {len(foot_sensors)}')
    clear=place_foot(center+np.array([-0.85,0.,-center[2]]))
    ground_count=int((d.sensordata[foot_sensors]>0).sum())
    place_foot(center+np.array([-0.85,0.,1.0]))
    air_count=int((d.sensordata[foot_sensors]>0).sum())
    if ground_count<=0 or air_count!=0: raise RuntimeError(f'Foot contact preflight failed: ground={ground_count}, air={air_count}')
    print(f'[FOOT CHECK PASS] floor={ground_count}, air={air_count}',flush=True)
    hit=place_foot(center)
    if clear!=0 or hit<=0:
        raise RuntimeError(f'Hurdle contact preflight failed: away={clear}, overlap={hit}')
    print(f'[CONTACT CHECK PASS] away={clear:g}, forced hurdle overlap={hit:g}',flush=True)
