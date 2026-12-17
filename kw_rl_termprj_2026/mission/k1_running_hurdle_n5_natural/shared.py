from dataclasses import asdict
from pathlib import Path
import torch
from source.tasks.velocity.config.k1_rev1.rl_cfg import robotis_k1_ppo_runner_cfg
from source.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.rl import RslRlVecEnvWrapper

def build(env,seed,log=None,iterations=1500,lr=.0001):
    cfg=robotis_k1_ppo_runner_cfg();cfg.seed=seed;cfg.max_iterations=iterations
    cfg.experiment_name='k1_running_hurdle_v4_natural';cfg.algorithm.learning_rate=lr;cfg.algorithm.schedule='fixed';cfg.save_interval=50
    wrapped=RslRlVecEnvWrapper(env,clip_actions=cfg.clip_actions)
    runner=VelocityOnPolicyRunner(wrapped,asdict(cfg),None if log is None else str(log),env.device)
    return wrapped,runner

def load_actor(runner,path,wrapped):
    from transfer import transplant_actor
    obs=wrapped.get_observations()
    assert obs['actor'].shape[-1]==86 and obs['critic'].shape[-1]==101
    assert torch.isfinite(obs['actor']).all() and torch.isfinite(obs['critic']).all()
    s=torch.load(Path(path).expanduser().resolve(strict=True),map_location='cpu',weights_only=False)['actor_state_dict']
    assert all(not v.is_floating_point() or torch.isfinite(v).all() for v in s.values())
    actor=runner.alg.actor
    width=s['mlp.0.weight'].shape[1]
    if width==80:
        transplant_actor(actor,s)
        print('[ACTOR PASS] Running V2 80 -> 86; original columns and normalizer retained, new MLP columns zero',flush=True)
    elif width==86:
        actor.load_state_dict(s,strict=True)
        print('[ACTOR PASS] strict 86 -> 86 load',flush=True)
    else:raise ValueError(f'Unexpected actor width {width}')


# V4 Natural fine-tuning
_original_load_actor = load_actor

def load_actor(runner, path, wrapped):
    _original_load_actor(runner, path, wrapped)

    checkpoint = torch.load(
        Path(path).expanduser().resolve(strict=True),
        map_location="cpu",
        weights_only=False,
    )

    runner.alg.critic.load_state_dict(
        checkpoint["critic_state_dict"],
        strict=True,
    )

    print("[V4 PASS] Pretrained critic loaded", flush=True)
    print("[V4] Fresh optimizer, fixed learning rate", flush=True)
