"""Read-only V4 jump -> V6 recovery in ONE physical environment.
Place inside k1_high_hurdle_jump_v6. No RSI reset, no training.
"""
import argparse
import copy
import os
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jump',type=Path,required=True)
    p.add_argument('--recovery',type=Path,required=True)
    p.add_argument('--rsi',type=Path,default=Path('logs/high_hurdle_recovery_v6/rsi_both_touch.pt'),help='signature validation only; never used to reset')
    p.add_argument('--num-envs',type=int,default=4)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--mode',choices=['direct','blend'],default='direct')
    p.add_argument('--blend-seconds',type=float,default=.2)
    p.add_argument('--steps',type=int,default=0,help='0: viewer; positive: headless control steps')
    a=p.parse_args()
    if a.num_envs<1 or a.steps<0 or a.blend_seconds<=0:p.error('invalid env count, steps or blend duration')
    for key in ('jump','recovery','rsi'):setattr(a,key,getattr(a,key).expanduser().resolve(strict=True))
    os.environ['JUMP_HEIGHT']='0.35'
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from mjlab.viewer import NativeMujocoViewer
    from mjlab.utils.torch import configure_torch_backends
    from shared import make_jump_env,check_layout,model_signature,build_runner,read_actor,foot_cfg,ground
    import jump_env as je
    import recovery_core as rc
    from recovery_env import extra_obs

    totals=dict(episodes=0,handoffs=0,successes=0,pre_fail=0,post_fail=0,timeouts=0)
    def data(env):
        if not hasattr(env,'_integrated'):
            env._integrated=dict(active=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device),rec=rc.initial_state(env.num_envs,env.device),stamp=-1)
        return env._integrated

    def reset(env,env_ids):
        d=data(env);ids=torch.arange(env.num_envs,device=env.device)[env_ids]
        d['active'][ids]=False
        for k,v in rc.initial_state(len(ids),env.device).items():d['rec'][k][ids]=v
        # Preserve the global per-control-step cache stamp for other live envs.

    def update(env):
        d=data(env);s=d['rec']
        if d['stamp']==env.common_step_counter:return d
        if not hasattr(env,'_integrated_feet'):env._integrated_feet=foot_cfg(env)
        fc=env._integrated_feet
        j=je.update(env,fc);root,feet,r=je.geometry(env,fc);bottom,lo,_=je.shapes(env);g=ground(env)
        hit=env.scene['jump_hurdle'].hit_history.any(1)
        active=d['active'].clone()
        # Update V6 metrics for states actually controlled by V6, not the handoff frame.
        if active.any():
            out=rc.transition(s,root,feet,bottom,lo,g,hit,r.projected_gravity_b,r.root_link_lin_vel_w,r.root_link_ang_vel_b,r.heading_w,env.step_dt)
            for k in s.keys() & out.keys():s[k][active]=out[k][active]
        # Exact geometric and contact gates used by collect_rsi.py.
        finite=torch.isfinite(torch.cat((root,feet.flatten(1),r.root_link_lin_vel_w,r.root_link_ang_vel_b),1)).all(1)
        new=~active&j['crossed']&j['landed']&j['touched'].all(1)&~j['failure']&g.any(1)&(lo>1.025).all(1)&(root[:,2]>.55)&(root[:,1].abs()<.32)&(feet[:,:,1].abs().amax(1)<.45)&finite
        if new.any():
            ids=new.nonzero().flatten()
            for k,v in rc.initial_state(len(ids),env.device).items():s[k][ids]=v
            s['phase_offset'][ids]=env.episode_length_buf[ids]*env.step_dt
            s['initial_vx'][ids]=r.root_link_lin_vel_w[ids,0]
            s['prev_ground'][ids]=g[ids];s['last_ground_x'][ids]=feet[ids,:,0];s['min_z'][ids]=root[ids,2]
            d['active'][ids]=True
            for i in ids.tolist():
                print(f'[HANDOFF env={i}] V4 -> V6 x={float(root[i,0]):.3f} y={float(root[i,1]):.3f} z={float(root[i,2]):.3f} vx={float(r.root_link_lin_vel_w[i,0]):.3f} ground={g[i].int().tolist()} phase_time={float(s["phase_offset"][i]):.3f}s NO_RESET',flush=True)
        d['failure']=torch.where(d['active'],s['failure'],j['failure'])
        d['success']=d['active']&s['success']&~d['failure']
        d['rec_timeout']=d['active']&(s['steps']>=round(6./env.step_dt))&~d['failure']&~d['success']
        d['stamp']=env.common_step_counter
        return d

    def fail(env):return update(env)['failure']
    def succeed(env):return update(env)['success']
    def rec_timeout(env):return update(env)['rec_timeout']
    def metrics(env,env_ids):
        d=data(env);s=d['rec'];j=je.state(env);ids=torch.arange(env.num_envs,device=env.device)[env_ids]
        valid=env.episode_length_buf[ids]>0
        if 'failure' not in d:return {}
        for i in ids[valid].tolist():
            active=bool(d['active'][i]);ok=bool(d['success'][i]);bad=bool(d['failure'][i]);totals['episodes']+=1;totals['handoffs']+=int(active);totals['successes']+=int(ok)
            if bad:totals['post_fail' if active else 'pre_fail']+=1
            elif not ok:totals['timeouts']+=1
            if active:
                why=','.join(k for k in ('low','tilt_failure','root_lane','foot_lane','collision') if bool(s[k][i])) or ('none' if ok else 'timeout/other')
            else:why='jump_failure' if bad else 'timeout_before_handoff'
            print(f'[END env={i}] crossed={int(j["crossed"][i])} landed={int(j["landed"][i])} handoff={int(active)} success={int(ok)} reason={why} walk={float(s["best_steps"][i])*env.step_dt:.3f}s distance={float(s["best_distance"][i]):.3f}m alt={int(s["best_alt"][i])} mean_vx={float(s["sum_vx"][i]/s["steps"][i].clamp_min(1)):.3f}',flush=True)
        if valid.any():print('[TOTAL] '+ ' '.join(f'{k}={v}' for k,v in totals.items()),flush=True)
        return {'success_rate':torch.tensor(totals['successes']/max(1,totals['episodes']),device=env.device)}

    configure_torch_backends()
    cfg=make_jump_env(play=True);check_layout(cfg);cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs
    # V4 has 10 seconds total, plus a separate V6 6 second timeout.
    cfg.events['integrated_reset']=EventTermCfg(func=reset,mode='reset')
    cfg.terminations.pop('jump_failure');cfg.terminations.pop('jump_success')
    cfg.terminations.update(integrated_failure=TerminationTermCfg(func=fail),integrated_success=TerminationTermCfg(func=succeed),integrated_recovery_timeout=TerminationTermCfg(func=rec_timeout,time_out=True))
    cfg.curriculum={'integrated':CurriculumTermCfg(func=metrics)}
    cfg.rewards={k:v for k,v in cfg.rewards.items() if k=='jump_lateral'}
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        bank=torch.load(a.rsi,map_location='cpu',weights_only=True)
        if model_signature(env)!=bank['signature']:raise RuntimeError('Robot/action layout differs from V6 RSI collection')
        del bank
        wrapped,runner,agent=build_runner(env,a.seed)
        runner.alg.actor.load_state_dict(read_actor(a.jump),strict=True)
        jump=runner.get_inference_policy(device=env.device)
        recovery=copy.deepcopy(runner.alg.actor)
        recovery.load_state_dict(read_actor(a.recovery),strict=True);recovery.eval().requires_grad_(False)
        # V4 and V6 share their first 80 inputs. V6 requires live recovery
        # features, not the six hurdle inputs. The original episode clock
        # remains continuous, exactly equivalent to phase_offset + rec steps.
        last=-1;cached=None
        @torch.inference_mode()
        def policy(obs):
            nonlocal last,cached
            if last==env.common_step_counter and cached is not None:return cached
            d=data(env);s=d['rec'];active=d['active']
            ja=jump(obs)
            if active.any():
                rx=obs.clone();rx['actor'][...,80:]=extra_obs(env)
                if 'critic' in rx:rx['critic'][...,95:]=extra_obs(env)
                expected=rc.phase_features(s['phase_offset'],s['steps'],env.step_dt)
                # Same moving command and elapsed clock as V6 training.
                err=(rx['actor'][active,9:11]-expected[active]).abs().max()
                if float(err)>2e-3:raise RuntimeError(f'Gait phase mismatch: {float(err):.6f}')
                ra=recovery(rx)
                if not torch.isfinite(ra).all():raise RuntimeError('Nonfinite V6 action')
                if agent.clip_actions is not None:
                    ja=ja.clamp(-agent.clip_actions,agent.clip_actions);ra=ra.clamp(-agent.clip_actions,agent.clip_actions)
                lam=active.float() if a.mode=='direct' else active.float()*((s['steps']+1)*env.step_dt/a.blend_seconds).clamp(0,1)
                ja=torch.lerp(ja,ra,lam[:,None])
            if not torch.isfinite(ja).all():raise RuntimeError('Nonfinite integrated action')
            last=env.common_step_counter;cached=ja;return ja
        print(f'[TEST] V4={a.jump.name} V6={a.recovery.name} mode={a.mode}; 35cm; {a.num_envs} envs; real jump, no RSI reset, no training',flush=True)
        if a.steps:
            obs,_=wrapped.reset()
            with torch.inference_mode():
                for _ in range(a.steps):obs,_,_,_=wrapped.step(policy(obs))
        else:NativeMujocoViewer(wrapped,policy).run()
    finally:
        print('[FINAL TOTAL] '+ ' '.join(f'{k}={v}' for k,v in totals.items()),flush=True)
        env.close()

if __name__=='__main__':main()
