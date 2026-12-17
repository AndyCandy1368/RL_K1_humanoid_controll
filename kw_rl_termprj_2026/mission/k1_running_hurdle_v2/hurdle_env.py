"""Running V2 + independent 3-hurdle height curriculum."""
from dataclasses import dataclass
import numpy as np
import torch
import mujoco
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import SubTerrainCfg,TerrainGeometry,TerrainOutput,TerrainGeneratorCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch,ContactSensorCfg
from mjlab.sensor.contact_sensor import ContactSensor
from source.assets.robots import K1_REV1_FOOT_COLLISION_GEOM_NAMES,K1_REV1_FOOT_SITE_NAMES
from k1_course.course_cfg import CourseCfg
import run_env as base
from run_core import results
import hurdle_core as hc
from transfer import geom_extents

COURSE=CourseCfg()
CENTERS=tuple(hc.FIRST+abs(float(y)-float(COURSE.low_hurdle_positions[0])) for y in COURSE.low_hurdle_positions)
assert len(CENTERS)==3 and CENTERS[0]<CENTERS[1]<CENTERS[2]
assert abs(COURSE.low_hurdle_height-hc.HEIGHTS[-1])<1e-6 and abs(COURSE.hurdle_thickness-hc.THICKNESS)<1e-6

@dataclass(kw_only=True)
class RunningTerrain(SubTerrainCfg):
    fixed_height:float|None=None
    def function(self,difficulty,spec,rng):
        flat=terrain_gen.BoxFlatTerrainCfg(size=self.size).function(difficulty,spec,rng)
        h=self.fixed_height if self.fixed_height is not None else hc.HEIGHTS[min(len(hc.HEIGHTS)-1,max(0,int(difficulty*len(hc.HEIGHTS))))]
        geoms=list(flat.geometries)
        for c in CENTERS:
            g=spec.body('terrain').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=(float(flat.origin[0])+c,float(flat.origin[1]),h/2),size=(hc.THICKNESS/2,COURSE.half_w,h/2),rgba=(.9,.65,.10,1),friction=(.8,.005,.0001))
            geoms.append(TerrainGeometry(geom=g))
        return TerrainOutput(origin=np.asarray(flat.origin),geometries=geoms)

class HurdleContactSensor(ContactSensor):
    def edit_spec(self,scene_spec,entities):
        geoms=[g for g in scene_spec.body('terrain').geoms if g.type==mujoco.mjtGeom.mjGEOM_BOX and np.allclose(np.asarray(g.size)[:2],[hc.THICKNESS/2,COURSE.half_w]) and any(np.isclose(g.size[2],h/2) for h in hc.HEIGHTS)]
        if len(geoms)!=len(self.cfg.primary.pattern):raise RuntimeError(f'Expected {len(self.cfg.primary.pattern)} hurdle geoms; found {len(geoms)}')
        for i,g in enumerate(geoms):g.name=f'run_hurdle_{i}'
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
class HurdleContactCfg(ContactSensorCfg):
    substeps:int=4
    def build(self):return HurdleContactSensor(self)

def state(env):
    if not hasattr(env,'_rh'):
        env._rh=hc.initial(env.num_envs,env.device)
        env._rh_streak=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        env._rh_centers=torch.tensor(CENTERS,device=env.device)
        env._rh_stamp=-1
    return env._rh

def reset(env,env_ids):
    for v in state(env).values():v[env_ids]=0

def height_of(env):
    t=env.scene.terrain;fixed=t.cfg.terrain_generator.sub_terrains['running_hurdle'].fixed_height
    if fixed is not None:return torch.full((env.num_envs,),fixed,device=env.device)
    return torch.tensor(hc.HEIGHTS,device=env.device)[t.terrain_levels]

def geometry(env,asset_cfg):
    r=env.scene['robot'].data;o=env.scene.env_origins
    return r.root_link_pos_w-o,r.site_pos_w[:,asset_cfg.site_ids]-o[:,None,:],r

def shapes(env):
    r=env.scene['robot'].data
    if not hasattr(env,'_rh_geoms'):
        m=env.sim.mj_model
        ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+n) for n in K1_REV1_FOOT_COLLISION_GEOM_NAMES]
        assert len(ids)==18 and min(ids)>=0
        env._rh_geoms=(torch.tensor(ids,device=env.device),torch.tensor(m.geom_size[ids],device=env.device,dtype=torch.float32),torch.tensor(m.geom_type[ids],device=env.device),torch.tensor(m.geom_rbound[ids],device=env.device,dtype=torch.float32))
    ids,size,types,rb=env._rh_geoms
    pos=r.data.geom_xpos[:,ids]-env.scene.env_origins[:,None,:];rot=r.data.geom_xmat[:,ids].reshape(-1,18,3,3)
    ext=geom_extents(rot,size,types,rb)
    bottom=(pos[...,2]-ext[...,1]).reshape(-1,2,9).amin(2)
    lo=(pos[...,0]-ext[...,0]).reshape(-1,2,9).amin(2)
    hi=(pos[...,0]+ext[...,0]).reshape(-1,2,9).amax(2)
    return bottom,lo,hi

def obs(env,asset_cfg):
    s=state(env);root,feet,r=geometry(env,asset_cfg)
    return hc.observation(s,root,feet,r.heading_w,height_of(env),env._rh_centers)

def update(env,asset_cfg):
    s=state(env)
    if env._rh_stamp!=env.common_step_counter:
        root,feet,r=geometry(env,asset_cfg);bottom,lo,hi=shapes(env)
        hit=env.scene['run_hurdle_contact'].hit_history.any(1)
        env._rh_fail=hc.update(s,root,feet,bottom,lo,hi,hit,r.root_link_lin_vel_w,height_of(env),env._rh_centers,env.step_dt)
        env._rh_stamp=env.common_step_counter
    return s

def failure(env,asset_cfg):
    fail=base.failure(env);update(env,asset_cfg)
    return fail|env._rh_fail

def reward(env,asset_cfg,key):
    s=update(env,asset_cfg);v=s[key]
    if key in ('pass_event','clean_event'):
        # Event terms are normalized by dt only for dt-scaled rewards.
        if not env.cfg.scale_rewards_by_dt:v=v*env.step_dt
        v=torch.where(env._rh_fail|env._run_failed,0.,v)
    return v

def metrics(env,env_ids,adaptive):
    s=state(env);r=base.state(env);t=env.scene.terrain
    ids=torch.arange(env.num_envs,device=env.device)[env_ids];ids=ids[r['steps'][ids]>0]
    h=height_of(env);mean_height=h.mean()*100
    if not len(ids):return dict(mean_height_cm=mean_height,target_share=(h>=.1429).float().mean())
    targets=env.command_manager.get_command('base_velocity')[ids,0]
    terminated=env.termination_manager.terminated[ids]
    survive,run_ok,vx,track=results(r,ids,targets,terminated,env.max_episode_length)
    passed=s['count'][ids];ok=run_ok&(passed==3)&~s['foot_lane'][ids];clean=ok&~s['contact'][ids]
    mean=lambda a:a.float().mean()
    target=h[ids]>=.1429
    out=dict(mean_height_cm=mean_height,target_share=mean(h>=.1429),target_episode_count=target.sum().float(),target_success_rate=(ok&target).sum().float()/target.sum().clamp_min(1),target_clean_rate=(clean&target).sum().float()/target.sum().clamp_min(1),first_rate=mean(passed>=1),second_rate=mean(passed>=2),third_rate=mean(passed>=3),success_rate=mean(ok),clean_success_rate=mean(clean),survival_rate=mean(survive),mean_passed=mean(passed),collision_rate=mean(s['contact'][ids]),mean_contact_s=mean(s['contact_s'][ids]),foot_lane_rate=mean(s['foot_lane'][ids]),lane_rate=mean(r['lane'][ids]),low_rate=mean(r['low'][ids]),tilt_rate=mean(r['tilt'][ids]),mean_vx=mean(vx),tracking_rate=mean(track),mean_abs_y=mean(r['y_sum'][ids]/r['measured'][ids].clamp_min(1)),mean_max_air_s=mean(r['max_air'][ids]),mean_peak_root_z=mean(r['peak_z'][ids]),mean_segment_vx=mean(s['segment_vx_sum'][ids]/s['segment_steps'][ids].clamp_min(1)),mean_segment_s=(s['done_time'][ids]*(passed==3)).sum()/(passed==3).sum().clamp_min(1))
    if getattr(env,'debug_run',False):
        for j,i in enumerate(ids.tolist()):print(f'[HURDLE END env={i}] h={float(h[i])*100:.1f}cm pass={int(passed[j])}/3 success={int(ok[j])} clean={int(clean[j])} survived={int(survive[j])} vx={float(vx[j]):.2f} segment={float(s["done_time"][i]):.2f}s contact={int(s["contact"][i])} lane={int(r["lane"][i]|s["foot_lane"][i])}',flush=True)
        tally=getattr(env,'_rh_tally',[0,0,0]);tally[0]+=len(ids);tally[1]+=int(ok.sum());tally[2]+=int(clean.sum());env._rh_tally=tally
        print(f'[TOTAL] episodes={tally[0]} success={tally[1]} clean={tally[2]}',flush=True)
    if adaptive:
        levels=t.terrain_levels[ids].clone()
        streak,up,down=hc.advancement(env._rh_streak[ids],ok,levels,len(hc.HEIGHTS)-1)
        env._rh_streak[ids]=streak
        t.update_env_origins(ids,up,down)
    return out

WEIGHTS={'pass_event':8.,'clean_event':3.,'clearance':1.5,'collision':-8.}

def make_env(speed=2.,height=None,play=False):
    if height is not None and not any(abs(height-h)<1e-6 for h in hc.HEIGHTS):raise ValueError('height must be .03,.05,.08,.11,.143')
    cfg=base.make_env(speed,speed,play=play)
    rows=1 if height is not None else len(hc.HEIGHTS)
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(size=(64.,3.),num_rows=rows,num_cols=4,curriculum=True,seed=7,sub_terrains={'running_hurdle':RunningTerrain(fixed_height=height)})
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.scene.sensors=tuple(cfg.scene.sensors or ())+(HurdleContactCfg(name='run_hurdle_contact',primary=ContactMatch(mode='geom',pattern=tuple(f'run_hurdle_{i}' for i in range(rows*4*3))),secondary=ContactMatch(mode='subtree',entity='robot',pattern='pelvis'),fields=('found',),reduce='none',num_slots=1,substeps=cfg.decimation),)
    cfg.events['rh_reset']=EventTermCfg(func=reset,mode='reset')
    feet=lambda:SceneEntityCfg('robot',site_names=K1_REV1_FOOT_SITE_NAMES,preserve_order=True)
    for group in ('actor','critic'):cfg.observations[group].terms['hurdle_geometry']=ObservationTermCfg(func=obs,params={'asset_cfg':feet()})
    cfg.terminations['run_failure']=TerminationTermCfg(func=failure,params={'asset_cfg':feet()})
    cfg.curriculum={'running_hurdle':CurriculumTermCfg(func=metrics,params={'adaptive':height is None and not play})}
    for key,w in WEIGHTS.items():cfg.rewards['rh_'+key]=RewardTermCfg(func=reward,weight=w,params={'asset_cfg':feet(),'key':key})
    print(f'[HURDLE CONFIG] centers={CENTERS} heights={hc.HEIGHTS if height is None else (height,)} speed={speed} actor=86 critic=101',flush=True)
    return cfg

def validate_contact_sensor(env):
    m=env.sim.mj_model;d=mujoco.MjData(m)
    if m.nkey:mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    h=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'run_hurdle_0')
    f=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+K1_REV1_FOOT_COLLISION_GEOM_NAMES[0])
    sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SENSOR,'run_hurdle_contact_run_hurdle_0_found')
    free=np.flatnonzero(m.jnt_type==int(mujoco.mjtJoint.mjJNT_FREE))
    if min(h,f,sid)<0 or len(free)!=1:raise RuntimeError('Hurdle sensor preflight: missing names or free joint')
    adr=int(m.jnt_qposadr[free[0]]);center=d.geom_xpos[h].copy();start=d.qpos.copy()
    def sample(target):
        d.qpos[:]=start;d.qvel[:]=0;mujoco.mj_forward(m,d)
        d.qpos[adr:adr+3]+=target-d.geom_xpos[f];mujoco.mj_forward(m,d)
        return float(d.sensordata[int(m.sensor_adr[sid])])
    away=sample(center+np.array([-.85,0.,.5]));hit=sample(center)
    if away!=0 or hit<=0:raise RuntimeError(f'Contact check failed away={away} overlap={hit}')
    print(f'[CONTACT CHECK PASS] away={away:g} overlap={hit:g}',flush=True)
