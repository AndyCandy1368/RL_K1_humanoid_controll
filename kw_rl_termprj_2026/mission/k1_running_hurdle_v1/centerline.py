"""Bounded PD centerline feedback through native body-frame velocity command.
No changes to robot states, action mapping or observations.
"""
import torch
from types import MethodType

KP = 0.8
KD = 0.2
MAX_WORLD_VY = 0.22
MAX_BODY_VY = 0.30

def lateral_command(y, vy, yaw, forward):
    desired = (-KP*y-KD*vy).clamp(-MAX_WORLD_VY, MAX_WORLD_VY)
    c = torch.cos(yaw)
    # Body-frame forward speed is kept unchanged, including curriculum identity.
    correction = (desired-forward*torch.sin(yaw))/c.clamp_min(.5)
    correction = correction.clamp(-MAX_BODY_VY, MAX_BODY_VY)
    # Native yaw controller handles large heading errors before lateral steering.
    correction = torch.where(c > .5, correction, torch.zeros_like(correction))
    return torch.nan_to_num(correction, nan=0., posinf=0., neginf=0.)

def install_centerline(env):
    term = env.command_manager.get_term('base_velocity')
    original = term._update_command
    robot = env.scene['robot']
    assert term.command.shape == (env.num_envs,3), term.command.shape
    def corrected(self, *args, **kwargs):
        original(*args, **kwargs)
        cmd = self.command
        data = robot.data
        y = data.root_link_pos_w[:,1]-env.scene.env_origins[:,1]
        vy = data.root_link_lin_vel_w[:,1]
        cmd[:,1] = lateral_command(y,vy,data.heading_w,cmd[:,0])
    term._update_command = MethodType(corrected,term)
    print(f'[CENTERLINE] kp={KP} kd={KD} body-vy limit={MAX_BODY_VY}; native yaw and vx retained',flush=True)
