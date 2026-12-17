"""Use the project's RSL-RL PPO runner, not a custom PPO implementation."""
import argparse, os, json
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=1024)
    p.add_argument('--iterations',type=int,default=1500)
    p.add_argument('--height',type=float,default=.35,choices=(.05,.10,.15,.20,.25,.30,.35))
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--lr',type=float,default=0.0001)
    p.add_argument('--out',type=Path,default=Path('logs/rsl_rl/k1_high_hurdle_jump_v4'))
    a=p.parse_args(); a.checkpoint=a.checkpoint.expanduser().resolve(strict=True)
    os.environ.setdefault('MUJOCO_GL','egl')
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
    from source.tasks.velocity.rl import VelocityOnPolicyRunner
    from jump_env import make_env, validate_contact_sensor
    configure_torch_backends()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for this run')
    cfg=make_env(fixed_height=a.height); cfg.seed=a.seed; cfg.scene.num_envs=a.num_envs
    cfg.sim.nan_guard.enabled=True
    agent=robotis_k1_ppo_runner_cfg(); agent.seed=a.seed; agent.max_iterations=a.iterations
    agent.experiment_name='k1_high_hurdle_jump_v4'; agent.algorithm.learning_rate=a.lr
    agent.save_interval=50
    log=(a.out/datetime.now().strftime('%Y-%m-%d_%H-%M-%S')).resolve(); log.mkdir(parents=True,exist_ok=False)
    (log/'run.json').write_text(json.dumps({**vars(a),'checkpoint':str(a.checkpoint),'out':str(a.out)},indent=2,default=str))
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        validate_contact_sensor(env)
        wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        runner=VelocityOnPolicyRunner(wrapped,asdict(agent),str(log),'cuda:0')
        old=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        runner.alg.actor.load_state_dict(old['actor_state_dict'],strict=True)
        assert all(torch.isfinite(v).all() for v in runner.alg.actor.state_dict().values() if v.is_floating_point()), 'Nonfinite actor checkpoint'
        del old
        # New critic and optimizer for the changed task; no prior iteration/curriculum state.
        print(f'[JUMP] Actor warm-started 86 -> 86 from {a.checkpoint}',flush=True)
        print(f'[JUMP] Critic and optimizer initialized anew; log: {log}',flush=True)
        obs=wrapped.get_observations()
        assert obs['actor'].shape[-1]==86 and obs['critic'].shape[-1]==101, str(obs)
        assert torch.isfinite(obs['actor']).all() and torch.isfinite(obs['critic']).all(), 'Nonfinite initial observation'
        runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=False)
    finally:
        env.close()

if __name__=='__main__': main()
