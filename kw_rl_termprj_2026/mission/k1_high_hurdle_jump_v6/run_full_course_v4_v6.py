"""Official full-course evaluation with Walking -> V4 -> V6 -> Walking.
Place this file in mission/k1_high_hurdle_jump_v6. No training or physical reset.
The official runner, referee, geometry and scoring files are not edited.
"""
import argparse
import copy
import importlib.util
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import torch

OPTIONS = None


def course_frame(p, hurdle_y=-2.0):
    # South = +forward; east = +left. Training hurdle center at x=.95.
    return torch.stack((.95+hurdle_y-p[...,1],p[...,0],p[...,2]),-1)


def course_velocity(v):
    return torch.stack((-v[...,1],v[...,0],v[...,2]),-1)


def course_yaw(yaw):
    return torch.atan2(torch.sin(yaw+math.pi/2),torch.cos(yaw+math.pi/2))


def zero_extra(env):
    return torch.zeros((env.num_envs,6),device=env.device)


def augmented_cfg(original, course, **kwargs):
    import mujoco
    import numpy as np
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.managers.observation_manager import ObservationTermCfg
    from jump_env import JumpContactSensor, JumpContactCfg
    from source.assets.robots import K1_REV1_FOOT_COLLISION_GEOM_NAMES
    cfg=original(course,**kwargs)
    if not (abs(course.high_hurdle_height-.35)<1e-6 and abs(course.hurdle_thickness-.10)<1e-6 and abs(course.half_w-.596)<1e-6):
        raise ValueError('Specialist trained for official 35 cm x 10 cm hurdle / 1.192 m track')
    class HighContact(JumpContactSensor):
        def edit_spec(self,scene_spec,entities):
            dims=[course.half_w,course.hurdle_thickness/2,course.high_hurdle_height/2]
            gs=[g for g in scene_spec.body('terrain').geoms if g.type==mujoco.mjtGeom.mjGEOM_BOX and np.allclose(g.size,dims,atol=1e-6)]
            if len(gs)!=1:raise RuntimeError(f'Expected one official high hurdle, got {len(gs)}')
            gs[0].name='bonus_high_sensor_geom'
            # Skip training terrain's x-oriented hurdle finder; same contact implementation.
            super(JumpContactSensor,self).edit_spec(scene_spec,entities)
    @dataclass
    class HighCfg(JumpContactCfg):
        def build(self):return HighContact(self)
    cfg.scene.sensors=tuple(cfg.scene.sensors or ()) + (
        HighCfg(name='bonus_high_contact',primary=ContactMatch(mode='geom',pattern=('bonus_high_sensor_geom',)),secondary=ContactMatch(mode='subtree',entity='robot',pattern='pelvis'),fields=('found',),reduce='none',num_slots=1,substeps=cfg.decimation),
        ContactSensorCfg(name='bonus_feet',primary=ContactMatch(mode='geom',pattern=tuple('robot/'+n for n in K1_REV1_FOOT_COLLISION_GEOM_NAMES)),secondary=ContactMatch(mode='body',pattern='terrain'),fields=('found',),reduce='none',num_slots=1))
    # Add observation slots only; no original observation term is replaced.
    for group in ('actor','critic'):
        cfg.observations[group].terms['specialist_extra']=ObservationTermCfg(func=zero_extra)
    # Existing official settings, including termination and physics, stay unchanged.
    return cfg


class Composite:
    def __init__(self,env,device,a):
        import mujoco
        from tensordict import TensorDict
        from k1_course import CourseCfg
        from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
        from source.tasks.velocity.rl import VelocityOnPolicyRunner
        from cyclo_mjlab_locomotion.velocity.config.k1_rev1.stairs_env_cfg import cyclo_k1_rev1_stairs_env_cfg
        from source.assets.robots import K1_REV1_FOOT_COLLISION_GEOM_NAMES
        from shared import read_actor,foot_cfg
        from jump_core import transplant_actor
        from recovery_core import initial_state
        self.u=env.unwrapped; self.a=a; self.c=CourseCfg(); self.n=self.u.num_envs; self.device=device; self.dt=self.u.step_dt
        self.r=self.u.scene['robot'].data; self.fc=foot_cfg(self.u)
        base=cyclo_k1_rev1_stairs_env_cfg(play=False)
        cfg=self.u.cfg
        assert list(cfg.actions)==list(base.actions) and all(asdict(cfg.actions[k])==asdict(base.actions[k]) for k in base.actions),'Action config mismatch'
        for group in ('actor','critic'):
            orig=base.observations[group].terms; curr=cfg.observations[group].terms
            assert list(curr)==list(orig)+['specialist_extra'],f'{group} observation order mismatch'
            # Corruption differs between play and train; semantic transforms must agree.
            for k in orig:
                for field in ('func','params','scale','clip'):
                    if getattr(orig[k],field,None)!=getattr(curr[k],field,None):
                        raise RuntimeError(f'{group}/{k}: {field} mismatch')
        bank=torch.load(a.rsi,map_location='cpu',weights_only=True);sig=bank['signature']
        term=self.u.action_manager.get_term('joint_pos')
        def vals(x):return x[0].detach().cpu().tolist() if isinstance(x,torch.Tensor) else float(x)
        for k,v in dict(action_names=list(term.target_names),scale=vals(term.scale),offset=vals(term.offset),step_dt=float(self.dt)).items():
            if v!=sig[k]:raise RuntimeError(f'RSI signature mismatch {k}: {v} vs {sig[k]}')
        m=self.u.sim.mj_model
        ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+n) for n in K1_REV1_FOOT_COLLISION_GEOM_NAMES]
        assert len(ids)==18 and min(ids)>=0
        self.ids=torch.tensor(ids,device=device);self.size=torch.tensor(m.geom_size[ids],device=device,dtype=torch.float32)
        self.types=torch.tensor(m.geom_type[ids],device=device);self.rb=torch.tensor(m.geom_rbound[ids],device=device,dtype=torch.float32)
        # Check the actual high hurdle position in the course frame.
        gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'bonus_high_sensor_geom')
        assert gid>=0
        self.high_gid=gid;self.geometry_checked=False
        assert abs(self.dt-.02)<1e-6
        cfg_agent=robotis_k1_ppo_runner_cfg()
        runner=VelocityOnPolicyRunner(env,asdict(cfg_agent),None,device)
        obs=env.get_observations(); assert obs['actor'].shape[-1]==86 and obs['critic'].shape[-1]==101
        runner.alg.actor.load_state_dict(read_actor(a.jump),strict=True)
        self.jump=runner.get_inference_policy(device=device)
        self.recovery=copy.deepcopy(runner.alg.actor);self.recovery.load_state_dict(read_actor(a.recovery),strict=True)
        self.walk=copy.deepcopy(runner.alg.actor);transplant_actor(self.walk,read_actor(a.walking))
        self.recovery.eval().requires_grad_(False);self.walk.eval().requires_grad_(False)
        # Original 80D walking function must agree with the previously collected native audit.
        x=bank['audit_actor_obs'].to(device);y=bank['audit_actor_output'].to(device)
        xx=torch.cat((x,torch.zeros_like(x[:,:6])),1)
        with torch.inference_mode():
            yy=self.walk(TensorDict({'actor':xx},batch_size=[len(xx)],device=device))
        err=float((yy-y).abs().max())
        if not math.isfinite(err) or err>1e-3:raise RuntimeError(f'Walking actor reference mismatch: {err}')
        self.clip=cfg_agent.clip_actions
        self.height=torch.full((self.n,),.35,device=device)
        self.mode=torch.zeros(self.n,dtype=torch.long,device=device)
        self.entry=torch.zeros_like(self.mode)
        self.last_ep=torch.full_like(self.mode,-1)
        self.last=-1;self.cached=None
        self.js=self.new_jump();self.rs=initial_state(self.n,device)
        print(f'[COURSE READY] walking audit max error={err:.6g}; 80+6 observations; unchanged action mapping; dt={self.dt}; 35cm',flush=True)

    def new_jump(self):
        from jump_core import walking_state
        def z(dtype=torch.float32):return torch.zeros(self.n,device=self.device,dtype=dtype)
        s={k:z(torch.bool) for k in ('collision','takeoff','crossed','landed','success','failure','low_failure')}
        s.update({k:z(torch.long) for k in ('phase','flight_steps','max_flight','hold','max_hold')})
        s.update({k:z() for k in ('peak_height','landing_tilt','landing_vz','min_landing_z')})
        s['clear_seen']=torch.zeros((self.n,2),device=self.device,dtype=torch.bool)
        s.update(walking_state(self.n,self.device));return s

    def clear(self,mask):
        from recovery_core import initial_state
        self.mode[mask]=0;self.entry[mask]=0
        for k,v in self.new_jump().items():self.js[k][mask]=v[mask]
        for k,v in initial_state(self.n,self.device).items():self.rs[k][mask]=v[mask]

    def reset(self):
        self.clear(torch.ones_like(self.mode,dtype=torch.bool));self.last=-1;self.cached=None;self.last_ep.fill_(-1)

    def geometry(self):
        from jump_core import geom_extents
        o=self.u.scene.env_origins;r=self.r
        root=course_frame(r.root_link_pos_w-o,self.c.high_hurdle_y)
        if not self.geometry_checked:
            h=course_frame(r.data.geom_xpos[:,self.high_gid]-o,self.c.high_hurdle_y)
            ref=h.new_tensor([.95,0.,.175])
            if not torch.allclose(h,ref.expand_as(h),atol=.003,rtol=0):raise RuntimeError(f'High hurdle course transform mismatch: {h.tolist()}')
            self.geometry_checked=True
            print('[GEOMETRY PASS] official high hurdle mapped to training center x=.95',flush=True)
        feet=course_frame(r.site_pos_w[:,self.fc.site_ids]-o[:,None,:],self.c.high_hurdle_y)
        pos=course_frame(r.data.geom_xpos[:,self.ids]-o[:,None,:],self.c.high_hurdle_y)
        rot=r.data.geom_xmat[:,self.ids].reshape(-1,18,3,3)
        rot=torch.stack((-rot[...,1,:],rot[...,0,:],rot[...,2,:]),-2)
        ext=geom_extents(rot,self.size,self.types,self.rb)
        bottom=(pos[...,2]-ext[...,1]).reshape(-1,2,9).amin(2)
        lo=(pos[...,0]-ext[...,0]).reshape(-1,2,9).amin(2)
        hi=(pos[...,0]+ext[...,0]).reshape(-1,2,9).amax(2)
        g=(self.u.scene['bonus_feet'].data.found.reshape(self.n,2,9)>0).any(2)
        hit=self.u.scene['bonus_high_contact'].hit_history.any(1)
        return root,feet,bottom,lo,hi,g,hit,course_velocity(r.root_link_lin_vel_w),course_yaw(r.heading_w)

    @torch.inference_mode()
    def __call__(self,obs):
        import jump_core as jc
        import recovery_core as rc
        ep=self.u.episode_length_buf
        stamp=int(self.u.common_step_counter)
        if self.last==stamp and self.cached is not None:return self.cached
        self.clear(ep<self.last_ep);self.last_ep.copy_(ep)
        root,feet,bottom,lo,hi,g,hit,vel,yaw=self.geometry()
        grav=self.r.projected_gravity_b;ang=self.r.root_link_ang_vel_b
        jmask=self.mode==1;rmask=self.mode==2
        elapsed=(ep-self.entry).clamp_min(0)
        # Before changing modes, update only the state controlled by the previous policy.
        if jmask.any():
            out=jc.transition(self.js,root,feet,bottom,lo,hi,g,hit,grav,vel,ang,self.height,self.dt)
            for k in self.js.keys() & out.keys():self.js[k][jmask]=out[k][jmask]
            j=self.js
            eligible=jmask&j['crossed']&j['landed']&j['touched'].all(1)&~j['failure']&g.any(1)&(lo>1.025).all(1)&(root[:,2]>.55)&(root[:,1].abs()<.32)&(feet[:,:,1].abs().amax(1)<.45)&torch.isfinite(obs['actor']).all(1)
            if eligible.any():
                for k,v in rc.initial_state(self.n,self.device).items():self.rs[k][eligible]=v[eligible]
                s=self.rs;s['phase_offset'][eligible]=elapsed[eligible]*self.dt;s['initial_vx'][eligible]=vel[eligible,0]
                s['prev_ground'][eligible]=g[eligible];s['last_ground_x'][eligible]=feet[eligible,:,0];s['min_z'][eligible]=root[eligible,2]
                self.mode[eligible]=2
                for i in eligible.nonzero().flatten().tolist():print(f'[HANDOFF env={i}] JUMP -> RECOVERY vx={float(vel[i,0]):.3f} local_x={float(root[i,0]):.3f} NO_RESET',flush=True)
            bad=jmask&~eligible&(j['failure']|(elapsed*self.dt>5.))
            self.mode[bad]=3
            for i in bad.nonzero().flatten().tolist():print(f'[JUMP FAIL env={i}] collision={int(j["collision"][i])} local={root[i].tolist()} -> walking fallback; official referee unchanged',flush=True)
        if rmask.any():
            out=rc.transition(self.rs,root,feet,bottom,lo,g,hit,grav,vel,ang,yaw,self.dt)
            for k in self.rs.keys() & out.keys():self.rs[k][rmask]=out[k][rmask]
            s=self.rs;end=rmask&(s['success']|s['failure']|(s['steps']*self.dt>=6.))
            self.mode[end]=3
            for i in end.nonzero().flatten().tolist():
                why=','.join(k for k in ('low','tilt_failure','root_lane','foot_lane','collision') if bool(s[k][i])) or ('success' if bool(s['success'][i]) else 'timeout')
                print(f'[RECOVERY END env={i}] success={int(s["success"][i])} reason={why} walk={float(s["best_steps"][i])*self.dt:.3f}s distance={float(s["best_distance"][i]):.3f} alt={int(s["best_alt"][i])} -> WALK NO_RESET',flush=True)
        # Activate near the actual V4 training spawn: 0.95m before hurdle.
        # Keep official follower until aligned in the final straight.
        start=(self.mode==0)&(root[:,0]>=0.)&(root[:,0]<.30)&(root[:,1].abs()<.24)&(yaw.abs()<.30)&(root[:,2]>.55)&(grav[:,2]<-.85)&(vel[:,0]>.02)
        if start.any():
            self.mode[start]=1;self.entry[start]=ep[start]
            for i in start.nonzero().flatten().tolist():print(f'[SWITCH env={i}] WALK -> JUMP distance={.95-float(root[i,0]):.3f} yaw={float(yaw[i]):.3f} vx={float(vel[i,0]):.3f}',flush=True)
        missed=(self.mode==0)&(root[:,0]>=.30)&(root[:,0]<.9)&(root[:,1].abs()<.596)
        self.mode[missed]=3
        for i in missed.nonzero().flatten().tolist():print(f'[SWITCH MISSED env={i}] local={root[i].tolist()} yaw={float(yaw[i]):.3f} -> walking fallback',flush=True)
        # Report actual local frame and do not force reset/teleport on a miss.
        jm=self.mode==1;rm=self.mode==2
        act=self.walk(obs)
        if (jm|rm).any():
            sp=obs.clone();x=sp['actor'];mask=jm|rm
            x[mask,6]=.65;x[mask,7]=0.;x[mask,8]=(-yaw[mask]).clamp(-.8,.8)
            steps=(ep-self.entry).clamp_min(0)
            phase=rc.phase_features(torch.zeros_like(steps,dtype=torch.float32),steps,self.dt)
            x[mask,9:11]=phase[mask]
            if jm.any():
                x[jm,80:]=jc.features(root,feet,yaw,self.height)[jm]
                ja=self.jump(sp);act[jm]=ja[jm]
            if rm.any():
                x[rm,80:]=torch.cat((vel,root[:,1:2],g.float()),1)[rm]
                # Recovery phase must equal capture phase + recovery steps.
                expected=rc.phase_features(self.rs['phase_offset'],self.rs['steps'],self.dt)
                err=(x[rm,9:11]-expected[rm]).abs().max()
                if float(err)>2e-3:raise RuntimeError(f'Recovery gait phase mismatch {float(err):.6g}')
                ra=self.recovery(sp);act[rm]=ra[rm]
        if not torch.isfinite(act).all():raise RuntimeError('Nonfinite composite action')
        self.last=stamp;self.cached=act;return act


def make_policy(env,device):return Composite(env,device,OPTIONS)


def main():
    global OPTIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--walking',type=Path,required=True);p.add_argument('--jump',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True)
    p.add_argument('--rsi',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'))
    a,rest=p.parse_known_args();OPTIONS=a
    for k in ('walking','jump','recovery','rsi'):setattr(a,k,getattr(a,k).resolve(strict=True))
    if any(x.split('=')[0] in ('--policy','--onnx','--checkpoint-file','--driver','--teleop','--L','--low-hurdle-height','--high-hurdle-height') for x in rest):p.error('Use official default course and driver for this test')
    mission=Path(__file__).resolve().parents[1];path=mission/'scripts/run_course.py'
    spec=importlib.util.spec_from_file_location('official_course_runner',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    original=mod.make_course_env_cfg
    mod.make_course_env_cfg=lambda course,**kwargs:augmented_cfg(original,course,**kwargs)
    if not any(x.split('=')[0]=='--csv' for x in rest):rest+=['--csv','logs/course_runs_v4_v6.csv']
    # Official CLI custom policy entry point; no edits to official files on disk.
    sys.argv=[str(path),'--policy','__main__:make_policy',*rest]
    mod.main()

if __name__=='__main__':main()
