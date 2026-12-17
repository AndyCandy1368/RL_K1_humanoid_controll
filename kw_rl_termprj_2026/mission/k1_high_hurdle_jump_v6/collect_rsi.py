"""Audit the unmodified walking actor and collect one V4 both-touch state per episode."""
import argparse,os,gc
from pathlib import Path
import torch


def audit_walking(path,seed):
    from shared import make_jump_env,check_layout,build_runner,read_actor
    from mjlab.envs import ManagerBasedRlEnv
    cfg=make_jump_env(play=True); base=check_layout(cfg)
    # Same robot/actions/command as jump, on flat ground, no jump state machine.
    cfg.scene.terrain=base.scene.terrain
    cfg.scene.terrain.terrain_type='plane'; cfg.scene.terrain.terrain_generator=None
    cfg.scene.sensors=base.scene.sensors
    cfg.observations=base.observations
    for group in cfg.observations.values():group.enable_corruption=False
    cfg.events.pop('jump_reset',None);cfg.curriculum={};cfg.rewards=base.rewards;cfg.terminations=base.terminations
    cfg.seed=seed;cfg.scene.num_envs=16;cfg.episode_length_s=6.
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        wrapped,runner,agent=build_runner(env,seed)
        runner.alg.actor.load_state_dict(read_actor(path),strict=True)
        policy=runner.get_inference_policy(device=env.device)
        obs,_=wrapped.reset()
        assert obs['actor'].shape[-1]==80 and obs['critic'].shape[-1]==95
        # Save native actor reference inputs and outputs for the 80->86 comparison.
        x=obs['actor'].detach().cpu().clone();y=policy(obs).detach().cpu().clone()
        start=env.scene['robot'].data.root_link_pos_w.clone();alive=torch.ones(env.num_envs,device=env.device,dtype=torch.bool)
        for _ in range(round(3/env.step_dt)):
            obs,_,done,_=wrapped.step(policy(obs));alive &= ~done.bool().reshape(-1)
        pos=env.scene['robot'].data.root_link_pos_w; dx=pos[:,0]-start[:,0];dy=(pos[:,1]-start[:,1]).abs()
        good=alive&(dx>.75)&(dy<.75)
        print(f'[WALK AUDIT] native 80D: alive={int(alive.sum())}/16 forward_and_lane={int(good.sum())}/16 mean_dx={float(dx.mean()):.3f} mean_abs_dy={float(dy.mean()):.3f}',flush=True)
        if int(good.sum())<12: raise RuntimeError('Walking baseline audit failed; investigate observation/command/model before RSI training')
        return {'audit_actor_obs':x,'audit_actor_output':y}
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--walking',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=1024);p.add_argument('--samples',type=int,default=2048)
    p.add_argument('--max-steps',type=int,default=4000);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--out',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'))
    a=p.parse_args();assert a.samples>=1024 and a.num_envs>0
    os.environ['JUMP_HEIGHT']='0.35';os.environ.setdefault('MUJOCO_GL','egl')
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.envs import ManagerBasedRlEnv
    from shared import make_jump_env,check_layout,build_runner,read_actor,model_signature,state_tensors,ground,foot_cfg
    from jump_env import state,geometry,shapes,validate_contact_sensor
    configure_torch_backends();a.checkpoint=a.checkpoint.resolve(strict=True);a.walking=a.walking.resolve(strict=True)
    with torch.inference_mode():
        audit=audit_walking(a.walking,a.seed)
        gc.collect();torch.cuda.empty_cache()
        cfg=make_jump_env(play=True);check_layout(cfg);cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
        env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
        try:
            validate_contact_sensor(env);wrapped,runner,_=build_runner(env,a.seed)
            runner.alg.actor.load_state_dict(read_actor(a.checkpoint),strict=True)
            policy=runner.get_inference_policy(device=env.device);obs,_=wrapped.reset()
            signature=model_signature(env);adr=signature['free_adr'];fc=foot_cfg(env)
            captured=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool);buf={};total=0
            for i in range(a.max_steps):
                obs,_,done,_=wrapped.step(policy(obs));captured &= ~done.bool().reshape(-1)
                s=state(env);root,feet,r=geometry(env,fc);bottom,lo,_=shapes(env);g=ground(env)
                eligible=s['crossed']&s['landed']&s['touched'].all(1)&~s['failure']&~captured&g.any(1)&(lo>1.025).all(1)&(root[:,2]>.55)&(root[:,1].abs()<.32)&(feet[:,:,1].abs().amax(1)<.45)&torch.isfinite(obs['actor']).all(1)
                ids=eligible.nonzero().flatten()[:a.samples-total]
                if len(ids):
                    captured[ids]=True
                    batch={k:v[ids].detach().clone() for k,v in state_tensors(env).items()}
                    batch['qpos'][:,adr:adr+3]-=env.scene.env_origins[ids]
                    batch.update(phase_offset=env.episode_length_buf[ids]*env.step_dt,ground=g[ids],
                        foot_x=feet[ids,:,0],root=root[ids],velocity=r.root_link_lin_vel_w[ids],yaw=r.heading_w[ids],
                        actor_obs=obs['actor'][ids],source_env=ids)
                    assert all(torch.isfinite(v).all() for v in batch.values() if v.is_floating_point()),'Nonfinite RSI capture'
                    for k,v in batch.items():buf.setdefault(k,[]).append(v.cpu())
                    total+=len(ids)
                    if total==a.samples or total//256!=(total-len(ids))//256:print(f'[CAPTURE] {total}/{a.samples} control_step={i+1}',flush=True)
                if total==a.samples:break
            if total<a.samples:raise RuntimeError(f'Only {total} distinct episode states collected; increase --max-steps')
            bank={k:torch.cat(v,0) for k,v in buf.items()}
            perm=torch.randperm(total,generator=torch.Generator().manual_seed(a.seed))
            bank={k:v[perm] for k,v in bank.items()};bank.update(audit)
            bank.update(signature=signature,source_checkpoint=str(a.checkpoint),walking_checkpoint=str(a.walking),train_count=int(.9*total))
            a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(bank,a.out)
            print(f'[RSI READY] {total} states; train={bank["train_count"]} holdout={total-bank["train_count"]} vx={bank["velocity"][:,0].mean():.3f}m/s; {a.out}',flush=True)
        finally:env.close()

if __name__=='__main__':main()
