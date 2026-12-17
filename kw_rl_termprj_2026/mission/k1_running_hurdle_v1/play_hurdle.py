import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--speed',type=float,default=2.);p.add_argument('--height',type=float,default=.143);p.add_argument('--num-envs',type=int,default=4);p.add_argument('--seed',type=int,default=7);p.add_argument('--steps',type=int,default=0)
    a=p.parse_args()
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer import NativeMujocoViewer
    from mjlab.utils.torch import configure_torch_backends
    from hurdle_env import make_env,validate_contact_sensor
    from shared import build,load_actor
    from centerline import install_centerline
    configure_torch_backends();cfg=make_env(a.speed,a.height,play=True);cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env.debug_run=True
    try:
        install_centerline(env)
        validate_contact_sensor(env)
        wrapped,runner=build(env,a.seed);load_actor(runner,a.checkpoint,wrapped)
        policy=runner.get_inference_policy(device=env.device)
        print(f'[HURDLE PLAY] fixed {a.speed:.2f}m/s height={a.height*100:.1f}cm; envs={a.num_envs}',flush=True)
        if a.steps:
            obs,_=wrapped.reset()
            with torch.inference_mode():
                for _ in range(a.steps):obs,_,_,_=wrapped.step(policy(obs))
        else:NativeMujocoViewer(wrapped,policy).run()
    finally:env.close()
if __name__=='__main__':main()
