"""Experimental no-reset V10 integration; preserves official course and low actor."""
import os
import sys
import math
from pathlib import Path
import torch
import run_full_course_balanced as balanced
old = balanced.old
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'k1_motion_prior_hurdle_v10'))
import hybrid_policy_v10 as v10

class FullCourseV10(old.FullComposite):
    def __init__(self, env, device, a):
        super().__init__(env, device, a)
        loader = v10.load_checkpoint_policy
        try:
            v10.load_checkpoint_policy = lambda e,p,d,task_id=None: self.walk if task_id is None else loader(e,p,d,task_id)
            self.v10 = v10.HybridPolicy(env, device)
        finally:
            v10.load_checkpoint_policy = loader
        # Raw actions must have identical meaning in both environments.
        aterm = self.u.action_manager.get_term('joint_pos')
        bterm = self.v10.jump_env.action_manager.get_term('joint_pos')
        assert list(aterm.target_names) == list(bterm.target_names)
        for name in ('scale','offset'):
            x = torch.as_tensor(getattr(aterm,name),device=device)
            y = torch.as_tensor(getattr(bterm,name),device=device)
            assert torch.allclose(x,y,atol=1e-6,rtol=0), f'V10 action {name} mismatch'
        self.target_y = self.v10.trigger_y
        self.reset_fsm()
        print(f'[V10 READY] stop_y={self.target_y:.3f}; action mapping PASS',flush=True)

    def reset_fsm(self):
        self.stage = 'COURSE'
        self.hold = 0
        self.elapsed = 0
        self.stamp10 = -1
        self.cached10 = None
        self.prev_ep10 = -1
        self.hit10 = False
        if hasattr(self,'v10'): self.v10.reset()

    def reset(self):
        super().reset()
        self.reset_fsm()

    @torch.inference_mode()
    def __call__(self, obs):
        stamp = int(self.u.common_step_counter)
        ep = int(self.u.episode_length_buf[0])
        if ep < self.prev_ep10: self.reset_fsm()
        if stamp == self.stamp10 and self.cached10 is not None: return self.cached10
        self.prev_ep10 = ep
        root,feet,bottom,lo,hi,g,hit,vel,yaw = self.geometry()
        x = float(root[0,1]); y = .95+self.c.high_hurdle_y-float(root[0,0])
        z = float(root[0,2]); heading = float(yaw[0]); speed = float(vel[0,:2].norm())
        upright = z > .60 and float(self.r.projected_gravity_b[0,2]) < -.90
        if self.stage == 'COURSE' and int(self.low_count[0]) == 3:
            self.stage = 'STOP'; self.elapsed = 0
            print(f'[V10 DECEL] y={y:.3f} speed={speed:.3f}',flush=True)
        if self.stage == 'STOP':
            self.elapsed += 1
            # Position feedback, including small reverse correction after overshoot.
            forward = max(-.20,min(.55,1.5*(y-self.target_y)))
            lateral = max(-.20,min(.20,-1.5*x))
            if abs(y-self.target_y)<.06: forward=0.
            if abs(x)<.04: lateral=0.
            sp=obs.clone(); a=sp['actor']
            a[:,6]=math.cos(heading)*forward+math.sin(heading)*lateral
            a[:,7]=-math.sin(heading)*forward+math.cos(heading)*lateral
            a[:,8]=max(-.6,min(.6,-2*heading))
            action=super().__call__(sp).clone()
            ready=(int(self.low_mode[0])==3 and abs(y-self.target_y)<.10 and abs(x)<.10 and speed<.10 and abs(heading)<.10 and upright and bool(g[0].all()) and float(self.r.root_link_ang_vel_b[0].norm())<.35)
            self.hold=self.hold+1 if ready else 0
            if self.elapsed%25==0: print(f'[V10 STOP] y={y:.3f} x={x:.3f} speed={speed:.3f} yaw={heading:.3f} hold={self.hold}',flush=True)
            if self.hold>=10:
                self.stage='JUMP'; self.v10.frame=0
                print(f'[V10 START] y={y:.3f} speed={speed:.3f} NO_RESET',flush=True)
            elif self.elapsed>=400:
                self.stage='FALLBACK'; print('[V10 STOP TIMEOUT] walking fallback',flush=True)
        elif self.stage=='COURSE':
            action=super().__call__(obs).clone()
        else:
            action=self.walk(obs).clone()
        if self.stage=='JUMP':
            self.hit10 |= bool(hit[0].any())
            i=self.v10.frame
            if i%10==0: print(f'[V10 JUMP] frame={i} y={y:.3f} z={z:.3f} speed={speed:.3f} hit={int(self.hit10)}',flush=True)
            action=self.v10.jump_step()
            if self.v10.frame>=len(self.v10.q):
                self.stage='DONE'
                print(f'[V10 END] y={y:.3f} z={z:.3f} hit={int(self.hit10)} -> WALK NO_RESET',flush=True)
        assert torch.isfinite(action).all()
        self.stamp10=stamp; self.cached10=action
        return action

def make_policy(env,device): return FullCourseV10(env,device,old.OPTIONS)

if __name__=='__main__': old.main()
