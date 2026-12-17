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
        import numpy as np
        data = np.load(v10.MOTION)
        pelvis = data['body_pos_w'][:, data['body_names'].astype(str).tolist().index('pelvis')]
        direction = pelvis[-1,:2]-pelvis[0,:2]
        direction /= np.linalg.norm(direction)
        self.start_frame = int(os.getenv('V10_START_FRAME','60'))
        assert 0 <= self.start_frame < 120
        self.target_y = self.v10.trigger_y - float((pelvis[self.start_frame,:2]-pelvis[0,:2]) @ direction)
        self.blend_steps = max(1, round(float(os.getenv('V10_BLEND_SEC','0.2')) / self.dt))
        self.reset_fsm()
        print(f'[V10 READY] switch_y={self.target_y:.3f}; action mapping PASS',flush=True)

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
        if self.stage == 'COURSE':
            # Preserve running after the third hurdle, as in Balanced V9B.
            if int(self.low_count[0]) == 3 and int(self.low_mode[0]) == 2:
                self.low_mode[:] = 1
            action = super().__call__(obs).clone()
            if (int(self.low_count[0]) == 3 and int(self.low_mode[0]) in (1,2)
                and y <= self.target_y and y > self.c.high_hurdle_y
                and abs(x)<.25 and abs(heading)<.30 and upright
                and float(vel[0,0]) > .5):
                self.stage = 'BLEND'
                self.blend_index = 0
                self.v10.frame = self.start_frame
                print(f'[V10 DIRECT START] frame={self.start_frame} y={y:.3f} speed={speed:.3f} NO_RESET',flush=True)
        elif self.stage == 'BLEND':
            self.low_mode[:] = 1
            action = super().__call__(obs).clone()
        else:
            action = self.walk(obs).clone()
        if self.stage in ('BLEND','JUMP'):
            self.hit10 |= bool(hit[0].any())
            i=self.v10.frame
            if i%10==0: print(f'[V10 JUMP] frame={i} y={y:.3f} z={z:.3f} speed={speed:.3f} hit={int(self.hit10)}',flush=True)
            jump_action=self.v10.jump_step()
            if self.stage == 'BLEND':
                t = self.blend_index / self.blend_steps
                alpha = t*t*(3.-2.*t)
                action = (1.-alpha)*action + alpha*jump_action
                print(f'[V10 BLEND] frame={i} alpha={alpha:.3f} y={y:.3f} z={z:.3f}',flush=True)
                self.blend_index += 1
                if t >= 1.:
                    self.stage = 'JUMP'
                    self.low_mode[:] = 3
            else:
                action = jump_action
            if self.v10.frame>=len(self.v10.q):
                self.stage='DONE'
                print(f'[V10 END] y={y:.3f} z={z:.3f} hit={int(self.hit10)} -> WALK NO_RESET',flush=True)
        assert torch.isfinite(action).all()
        self.stamp10=stamp; self.cached10=action
        return action

def make_policy(env,device): return FullCourseV10(env,device,old.OPTIONS)

if __name__=='__main__': old.main()
