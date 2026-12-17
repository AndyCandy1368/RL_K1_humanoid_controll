"""PPO only after captured RSI, native walking audit and restore checks."""
import argparse,os,json
from pathlib import Path
from datetime import datetime
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True,help='original walking actor model_9998.pt')
    p.add_argument('--rsi',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'))
    p.add_argument('--num-envs',type=int,default=1024);p.add_argument('--iterations',type=int,default=1500)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--out',type=Path,default=Path('logs/rsl_rl/k1_high_hurdle_jump_v6'))
    a=p.parse_args();os.environ['JUMP_HEIGHT']='0.35';os.environ.setdefault('MUJOCO_GL','egl')
    from mjlab.utils.torch import configure_torch_backends
    from shared import build_runner,read_actor
    from recovery_env import make_env,RecoveryEnv,validate_reset
    from jump_core import transplant_actor
    from tensordict import TensorDict
    configure_torch_backends();a.checkpoint=a.checkpoint.resolve(strict=True);a.rsi=a.rsi.resolve(strict=True)
    bank=torch.load(a.rsi,map_location='cpu',weights_only=True)
    assert len(bank['qpos'])>=1024 and bank['walking_checkpoint']==str(a.checkpoint),'RSI/audit checkpoint mismatch'
    cfg=make_env();cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    log=(a.out/datetime.now().strftime('%Y-%m-%d_%H-%M-%S')).resolve();log.mkdir(parents=True,exist_ok=False)
    (log/'run.json').write_text(json.dumps(vars(a),indent=2,default=str))
    env=RecoveryEnv(cfg,'cuda:0',bank,'train')
    try:
        validate_reset(env)
        wrapped,runner,_=build_runner(env,a.seed,log,a.iterations,a.lr)
        transplant_actor(runner.alg.actor,read_actor(a.checkpoint))
        # Compare against the original native 80D actor, not against itself.
        with torch.no_grad():
            x=bank['audit_actor_obs'].to(env.device);expected=bank['audit_actor_output'].to(env.device)
            xx=torch.cat((x,torch.randn((len(x),6),device=env.device)),1)
            policy=runner.get_inference_policy(device=env.device)
            pred=policy(TensorDict({'actor':xx},batch_size=[len(x)],device=env.device))
            err=float((pred-expected).abs().max())
            if err>1e-4 or not torch.isfinite(pred).all():raise RuntimeError(f'Native walking output mismatch {err}')
        print(f'[ACTOR PASS] native 80 -> recovery 86 output max_error={err:.8f}; 23 actions',flush=True)
        print(f'[RECOVERY PPO] 100% RSI; no jump or teacher reward; {a.num_envs} envs; log={log}',flush=True)
        runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=False)
    finally:env.close()

if __name__=='__main__':main()
