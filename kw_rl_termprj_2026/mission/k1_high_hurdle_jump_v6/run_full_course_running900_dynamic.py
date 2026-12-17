"""Official full-course evaluation with Walking -> Running Hurdle -> Walking -> V4 -> V6 -> Walking.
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
        # Validate against the currently selected walking checkpoint.
        native_state = read_actor(a.walking)

        native = copy.deepcopy(self.walk)

        first = native.mlp[0]

        native.mlp[0] = torch.nn.Linear(
            80,
            first.out_features,
            bias=first.bias is not None,
            device=first.weight.device,
            dtype=first.weight.dtype,
        )

        # Restore original 80D normalization buffers.
        for name, buf in list(native.named_buffers()):
            if name not in native_state:
                continue

            src_buf = native_state[name]

            if buf.shape != src_buf.shape:
                parent_name, attr = name.rsplit(".", 1)
                parent = native.get_submodule(parent_name)
                setattr(parent, attr, src_buf.to(buf).clone())

        native.load_state_dict(native_state, strict=True)
        native.eval().requires_grad_(False)

        x = bank['audit_actor_obs'].to(device)
        xx = torch.cat((x, torch.zeros_like(x[:, :6])), 1)

        with torch.inference_mode():
            y = native(TensorDict(
                {'actor': x},
                batch_size=[len(x)],
                device=device
            ))

            yy = self.walk(TensorDict(
                {'actor': xx},
                batch_size=[len(xx)],
                device=device
            ))

        err = float((yy - y).abs().max())

        if not math.isfinite(err) or err > 1e-3:
            raise RuntimeError(
                f'Walking actor dynamic reference mismatch: {err}'
            )

        print(
            f'[DYNAMIC WALK AUDIT PASS] {a.walking.name}, '
            f'max_error={err:.8f}',
            flush=True
        )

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


# Low hurdle specialist: preserve training features and centerline command.
def low_frame_shift(c):
    return 2.5+float(c.low_hurdle_positions[0])-(.95+c.high_hurdle_y)

def low_observation(count,root,feet,yaw,centers):
    front=centers[count.clamp_max(2)]-.05
    done=count==3
    def distance(x):return torch.where(done,torch.full_like(x,-2.),(front-x).clamp(-2.,2.))
    return torch.stack((distance(root[:,0]),torch.atan2(-torch.sin(yaw),torch.cos(yaw)),torch.where(done,0.,torch.full_like(yaw,.143)),torch.where(done,0.,torch.full_like(yaw,.10)),distance(feet[:,0,0]),distance(feet[:,1,0])),-1)

def low_lateral(y,vy,yaw,vx):
    desired=(-.8*y-.2*vy).clamp(-.22,.22)
    c=torch.cos(yaw)
    correction=((desired-vx*torch.sin(yaw))/c.clamp_min(.5)).clamp(-.30,.30)
    return torch.nan_to_num(torch.where(c>.5,correction,torch.zeros_like(correction)),nan=0.,posinf=0.,neginf=0.)

def low_pass(count,root,lo,centers,active):
    far=centers[count.clamp_max(2)]+.05
    return active&(count<3)&(root[:,0]>far)&(lo>far[:,None]+.015).all(1)

class FullComposite(Composite):
    def __init__(self,env,device,a):
        super().__init__(env,device,a)
        from shared import read_actor
        import mujoco
        import numpy as np
        self.low_actor=copy.deepcopy(self.recovery)
        self.low_actor.load_state_dict(read_actor(a.low),strict=True)
        self.low_actor.eval().requires_grad_(False)
        c=self.c
        assert abs(c.low_hurdle_height-.143)<1e-6
        self.low_shift=low_frame_shift(c)
        self.low_centers=torch.tensor([2.5+float(c.low_hurdle_positions[0])-float(y) for y in c.low_hurdle_positions],device=device)
        assert torch.allclose(self.low_centers,self.low_centers.new_tensor([2.5,2.5+1.9444444,2.5+2*1.9444444]),atol=.003,rtol=0)
        m=self.u.sim.mj_model
        dims=np.array([c.half_w,.05,.143/2])
        ids=[i for i in range(m.ngeom) if int(m.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_BOX) and np.allclose(m.geom_size[i],dims,atol=1e-6)]
        if len(ids)!=3:raise RuntimeError(f'Expected 3 official low hurdles; got {ids}')
        self.low_ids=ids;self.low_geometry_checked=False
        self.low_mode=torch.zeros_like(self.mode) # 0 waiting, 1 running, 2 blending, 3 finished/fallback
        self.low_count=torch.zeros_like(self.mode)
        self.low_entry=torch.zeros_like(self.mode)
        self.low_blend_entry=torch.zeros_like(self.mode)
        self.low_stamp=-1;self.low_cached=None
        print(f'[LOW READY] strict 86D actor {a.low.name}, speed={a.low_speed}, centers={self.low_centers.tolist()}, blend={a.low_blend}s',flush=True)

    def clear(self,mask):
        super().clear(mask)
        if hasattr(self,'low_mode'):
            for x in (self.low_mode,self.low_count,self.low_entry,self.low_blend_entry):x[mask]=0

    def reset(self):
        super().reset();self.low_stamp=-1;self.low_cached=None

    @torch.inference_mode()
    def __call__(self,obs):
        stamp=int(self.u.common_step_counter)
        if self.low_stamp==stamp and self.low_cached is not None:return self.low_cached
        # Existing high-hurdle state machine and walking actor remain unchanged.
        act=super().__call__(obs).clone()
        ep=self.u.episode_length_buf
        root,feet,bottom,lo,hi,g,hit,vel,yaw=self.geometry()
        root=root.clone();feet=feet.clone();root[:,0]+=self.low_shift;feet[:,:,0]+=self.low_shift;lo=lo+self.low_shift
        if not self.low_geometry_checked:
            p=course_frame(self.r.data.geom_xpos[:,self.low_ids]-self.u.scene.env_origins[:,None,:],self.c.high_hurdle_y)
            p[...,0]+=self.low_shift
            xs=p[...,0].sort(1).values
            if not torch.allclose(xs,self.low_centers.expand_as(xs),atol=.003,rtol=0) or not torch.allclose(p[...,1],torch.zeros_like(p[...,1]),atol=.003,rtol=0) or not torch.allclose(p[...,2],torch.full_like(p[...,2],.143/2),atol=.003,rtol=0):raise RuntimeError(f'Low course geometry mismatch: {p.tolist()}')
            self.low_geometry_checked=True
            print('[LOW GEOMETRY PASS] 3 official hurdles mapped to training coordinates',flush=True)
        distance=self.low_centers[0]-root[:,0]
        upright=(root[:,2]>.55)&(self.r.projected_gravity_b[:,2]<-.85)
        eligible=(self.low_mode==0)&(self.mode==0)&(distance>.55)&(distance<=2.5)&(root[:,1].abs()<.24)&(yaw.abs()<.25)&upright&(vel[:,0]>.03)
        self.low_mode[eligible]=1;self.low_entry[eligible]=ep[eligible]
        for i in eligible.nonzero().flatten().tolist():print(f'[LOW SWITCH env={i}] WALK -> RUN distance={float(distance[i]):.3f} vx={float(vel[i,0]):.3f} NO_RESET',flush=True)
        missed=(self.low_mode==0)&(distance<=.55)&(distance>-.3)&(root[:,1].abs()<.596)
        self.low_mode[missed]=3
        for i in missed.nonzero().flatten().tolist():print(f'[LOW MISSED env={i}] approach not aligned; keep WALK',flush=True)
        running=self.low_mode==1
        bad=running&((root[:,2]<.45)|(self.r.projected_gravity_b[:,2]>-.342)|(root[:,1].abs()>.50)|(feet[:,:,1].abs()>.55).any(1)|((ep-self.low_entry)*self.dt>10.)|(self.mode!=0))
        self.low_mode[bad]=3
        for i in bad.nonzero().flatten().tolist():print(f'[LOW FALLBACK env={i}] pass={int(self.low_count[i])}/3 local={root[i].tolist()} -> WALK; official referee unchanged',flush=True)
        passed=low_pass(self.low_count,root,lo,self.low_centers,self.low_mode==1)
        self.low_count+=passed.long()
        for i in passed.nonzero().flatten().tolist():print(f'[LOW PASS env={i}] {int(self.low_count[i])}/3 vx={float(vel[i,0]):.3f} elapsed={float(ep[i]-self.low_entry[i])*self.dt:.2f}s',flush=True)
        done=passed&(self.low_count==3)
        self.low_mode[done]=2;self.low_blend_entry[done]=ep[done]
        for i in done.nonzero().flatten().tolist():print(f'[LOW HANDOFF env={i}] RUN -> WALK blend={self.a.low_blend:.2f}s NO_RESET',flush=True)
        alpha=((ep-self.low_blend_entry)*self.dt/self.a.low_blend).clamp(0.,1.)
        blending=self.low_mode==2
        end=blending&((alpha>=1.)|(self.mode!=0)|(root[:,2]<.45)|(self.r.projected_gravity_b[:,2]>-.342))
        self.low_mode[end]=3
        mask=(self.low_mode==1)|(self.low_mode==2)
        if mask.any():
            sp=obs.clone();x=sp['actor']
            vx=torch.full_like(yaw,self.a.low_speed)
            # Keep the learned command at its trained speed; blend actions to the official walking policy.
            x[mask,6]=vx[mask]
            x[mask,7]=low_lateral(root[:,1],vel[:,1],yaw,vx)[mask]
            x[mask,8]=(-yaw).clamp(-.8,.8)[mask]
            # Native gait observation stays continuous across the handoff.
            x[mask,80:]=low_observation(self.low_count,root,feet,yaw,self.low_centers)[mask]
            ra=self.low_actor(sp)
            w=torch.where(self.low_mode==2,1.-alpha,torch.ones_like(alpha))
            act[mask]=w[mask,None]*ra[mask]+(1.-w[mask,None])*act[mask]
        if not torch.isfinite(act).all():raise RuntimeError('Nonfinite full course action')
        self.low_stamp=stamp;self.low_cached=act
        return act


def make_policy(env,device):return FullComposite(env,device,OPTIONS)


def main():
    global OPTIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--walking',type=Path,required=True);p.add_argument('--jump',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True)
    p.add_argument('--rsi',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'))
    p.add_argument('--low',type=Path,required=True);p.add_argument('--low-speed',type=float,default=2.0);p.add_argument('--low-blend',type=float,default=.5)
    a,rest=p.parse_known_args();OPTIONS=a
    if not 0.5<=a.low_speed<=2.0 or not 0.1<=a.low_blend<=2.0:p.error('low-speed must be .5..2 and low-blend .1..2')
    for k in ('walking','jump','recovery','rsi','low'):setattr(a,k,getattr(a,k).resolve(strict=True))
    if any(x.split('=')[0] in ('--policy','--onnx','--checkpoint-file','--driver','--teleop','--L','--low-hurdle-height','--high-hurdle-height') for x in rest):p.error('Use official default course and driver for this test')
    mission=Path(__file__).resolve().parents[1];path=mission/'scripts/run_course.py'
    spec=importlib.util.spec_from_file_location('official_course_runner',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    original=mod.make_course_env_cfg
    mod.make_course_env_cfg=lambda course,**kwargs:augmented_cfg(original,course,**kwargs)
    if not any(x.split('=')[0]=='--csv' for x in rest):rest+=['--csv','logs/course_runs_running900_v4_v6.csv']
    # Official CLI custom policy entry point; no edits to official files on disk.
    sys.argv=[str(path),'--policy','__main__:make_policy',*rest]
    mod.main()

if __name__=='__main__':main()
