import argparse,os,json
from pathlib import Path
from datetime import datetime

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--num-envs',type=int,default=1024);p.add_argument('--iterations',type=int,default=1500);p.add_argument('--seed',type=int,default=7);p.add_argument('--lr',type=float,default=.0001);p.add_argument('--speed',type=float,default=2.);p.add_argument('--height',type=float,default=None);p.add_argument('--out',type=Path,default=Path('logs/rsl_rl/k1_running_hurdle_v2'))
    a=p.parse_args();a.checkpoint=a.checkpoint.resolve(strict=True);os.environ.setdefault('MUJOCO_GL','egl')
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from hurdle_env import WEIGHTS,validate_contact_sensor
    from natural_env import make_env
    from shared import build,load_actor
    from centerline import install_centerline
    configure_torch_backends();cfg=make_env(a.speed,a.height);cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    log=(a.out/datetime.now().strftime('%Y-%m-%d_%H-%M-%S')).resolve();log.mkdir(parents=True,exist_ok=False)
    (log/'run.json').write_text(json.dumps(dict(vars(a),weights=WEIGHTS),default=str,indent=2))
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        install_centerline(env)
        validate_contact_sensor(env)
        wrapped,runner=build(env,a.seed,log,a.iterations,a.lr);load_actor(runner,a.checkpoint,wrapped)
        print(f'[HURDLE TRAIN] {a.speed:.2f}m/s; fixed_height={a.height}; pretrained actor/critic; fresh optimizer; log={log}',flush=True)
        runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=False)
    finally:env.close()
if __name__=='__main__':main()
