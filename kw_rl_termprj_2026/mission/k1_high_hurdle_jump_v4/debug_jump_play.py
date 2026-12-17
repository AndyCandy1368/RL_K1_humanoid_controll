"""Read-only diagnostic viewer. V4 gait diagnostic."""
import runpy
from pathlib import Path
import torch
import jump_env
from jump_core import CENTER, THICKNESS

_original = jump_env.transition
_stats = None

def traced(s, root, feet, bottom, lo, hi, ground, hit, gravity, vel, ang, height, dt):
    global _stats
    out = _original(s, root, feet, bottom, lo, hi, ground, hit, gravity, vel, ang, height, dt)
    far = CENTER + THICKNESS / 2
    finite = torch.isfinite(torch.cat((root, feet.flatten(1), bottom, lo, hi, gravity, vel, ang),1)).all(1)
    air = ~ground.any(1)
    flight = (s['phase']==1) | ((s['phase']==0)&(root[:,0]>CENTER-THICKNESS/2-.72)&(root[:,0]<CENTER-THICKNESS/2+.03)&air&(vel[:,2]>.12)&(hi<CENTER-THICKNESS/2+.04).all(1)&~out['failure'])
    passed = (lo>far+.025).all(1)&(root[:,0]>far+.05)
    bad = dict(nonfinite=~finite, low=root[:,2]<.45, tilt=gravity[:,2]>-.342,
               root_lane=root[:,1].abs()>.42, foot_lane=(feet[:,:,1].abs()>.516).any(1),
               hurdle=out['collision'], premature_touch=flight&~air&~out['crossed'])
    gates = dict(passed=passed, tilt=gravity[:,2]<-.85, height=root[:,2]>.55,
                 spin=ang.norm(dim=1)<3., forward=vel[:,0]>.05)
    if _stats is None or _stats['n'] != root.shape[0]:
        _stats = dict(n=root.shape[0], count=torch.zeros_like(s['hold']), best=torch.zeros_like(s['hold']),
                      gates={k:torch.zeros_like(s['hold']) for k in gates})
    fresh = (s['phase']==0)&~s['takeoff']&~s['crossed']&~s['landed']
    _stats['count'][fresh]=0; _stats['best'][fresh]=0
    for v in _stats['gates'].values(): v[fresh]=0
    recovery = out['phase']==2
    _stats['count'] += recovery.long()
    _stats['best'] = torch.maximum(_stats['best'],out['hold'])
    for k,v in gates.items(): _stats['gates'][k] += (recovery&~v).long()
    landed_now=out['landed']&~s['landed']
    done=out['failure']|out['success']
    for i in (landed_now|done).nonzero().flatten().tolist():
        tilt=float(torch.rad2deg(torch.acos((-gravity[i,2]).clamp(-1,1))))
        detail=f'x={float(root[i,0]):.3f} y={float(root[i,1]):.3f} z={float(root[i,2]):.3f} tilt={tilt:.1f}deg spin={float(ang[i].norm()):.2f} vx={float(vel[i,0]):.2f} vz={float(vel[i,2]):.2f} foot_y_max={float(feet[i,:,1].abs().max()):.3f}'
        if landed_now[i]: print(f'[LAND env={i}] {detail}',flush=True)
        if done[i]:
            reasons=','.join(k for k,v in bad.items() if bool(v[i])) or 'none'
            blocked=','.join(f'{k}:{int(v[i])}' for k,v in _stats['gates'].items())
            print(f'[END env={i}] success={int(out["success"][i])} crossed={int(out["crossed"][i])} landed={int(out["landed"][i])} reasons={reasons} {detail}',flush=True)
            print(f'[RECOVERY env={i}] steps={int(_stats["count"][i])} best_hold={float(_stats["best"][i])*dt:.3f}s gate_fail_steps={blocked}',flush=True)
            print(f'[WALK env={i}] both_touch={int(out["touched"][i].all())} ready={int(out["walk_ready"][i])} best_walk={float(out["best_walk_steps"][i])*dt:.3f}s best_distance={float(out["best_walk_distance"][i]):.3f}m alternations={int(out["best_alternations"][i])} peak_foot={float(out["max_post_foot"][i]):.3f}m',flush=True)
    return out

jump_env.transition = traced
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('play_jump.py')),run_name='__main__')
