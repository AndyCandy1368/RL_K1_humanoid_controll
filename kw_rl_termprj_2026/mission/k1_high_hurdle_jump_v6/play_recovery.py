"""Native MuJoCo viewer or deterministic held-out RSI evaluation."""
import argparse,os
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--rsi',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'))
    p.add_argument('--num-envs',type=int,default=4);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--steps',type=int,default=0,help='0: native viewer; positive: headless control steps')
    a=p.parse_args();os.environ['JUMP_HEIGHT']='0.35'
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.viewer import NativeMujocoViewer
    from shared import build_runner,read_actor
    from recovery_env import make_env,RecoveryEnv,validate_reset
    configure_torch_backends();bank=torch.load(a.rsi.resolve(strict=True),map_location='cpu',weights_only=True)
    cfg=make_env(play=True);cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    env=RecoveryEnv(cfg,'cuda:0',bank,'holdout',debug=True)
    try:
        validate_reset(env);wrapped,runner,_=build_runner(env,a.seed)
        runner.alg.actor.load_state_dict(read_actor(a.checkpoint),strict=True)
        policy=runner.get_inference_policy(device=env.device)
        print('[PLAY] held-out landing RSI, deterministic recovery only',flush=True)
        if a.steps:
            obs,_=wrapped.reset()
            with torch.inference_mode():
                for _ in range(a.steps):obs,_,_,_=wrapped.step(policy(obs))
        else:NativeMujocoViewer(wrapped,policy).run()
    finally:env.close()

if __name__=='__main__':main()
