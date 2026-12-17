"""Pure torch metrics and success-gated curriculum for flat forward locomotion."""
import torch

SPEEDS=(0.8,1.2,1.5,1.8,2.0)

def initial(n,device):
    f=lambda:torch.zeros(n,device=device)
    b=lambda:torch.zeros(n,dtype=torch.bool,device=device)
    return dict(steps=f(), measured=f(), vx_sum=f(), track=f(), y_sum=f(), peak_y=f(), vy_sum=f(), air=f(), air_streak=f(), max_air=f(), peak_z=f(), low=b(), tilt=b(), lane=b(), invalid=b())

def update(s,root,vel,gravity,ground,target,dt):
    finite=torch.isfinite(torch.cat((root,vel,gravity),1)).all(1)
    root=torch.nan_to_num(root); vel=torch.nan_to_num(vel); gravity=torch.nan_to_num(gravity)
    low=root[:,2]<.45; tilt=gravity[:,2]>-.342; lane=root[:,1].abs()>.50
    s['steps']+=1
    measure=s['steps']*dt>1.0
    s['measured']+=measure
    s['vx_sum']+=vel[:,0]*measure
    s['track']+=measure & ((vel[:,0]-target).abs()<=.20*target+.05) & (vel[:,1].abs()<=.30)
    s['y_sum']+=root[:,1].abs()*measure
    s['peak_y']=torch.maximum(s['peak_y'],root[:,1].abs())
    s['vy_sum']+=vel[:,1].abs()*measure
    air=~ground.any(1)
    s['air']+=air&measure
    s['air_streak']=torch.where(air,s['air_streak']+dt,0.)
    s['max_air']=torch.maximum(s['max_air'],s['air_streak'])
    s['peak_z']=torch.maximum(s['peak_z'],root[:,2])
    for k,v in [('low',low),('tilt',tilt),('lane',lane),('invalid',~finite)]:s[k]|=v
    return low|tilt|lane|~finite

def results(s,ids,target,terminated,episode_steps):
    n=s['measured'][ids].clamp_min(1)
    vx=s['vx_sum'][ids]/n; track=s['track'][ids]/n
    survived=(s['steps'][ids]>=episode_steps)&~terminated
    ok=survived&(vx>=.9*target)&(vx<=1.15*target)&(track>=.8)&(s['max_air'][ids]<=.30)
    return survived,ok,vx,track

class Schedule:
    def __init__(self,start=.8,maximum=2.,window=512,threshold=.90):
        if start<=0 or maximum<start or maximum>2.5:raise ValueError('Require 0 < start <= max <= 2.5 m/s')
        self.speeds=tuple(sorted(set([float(start),float(maximum)]+[x for x in SPEEDS if start<x<maximum])))
        self.stage=0; self.n=0; self.ok=0; self.last_rate=0.; self.window=window; self.threshold=threshold
    @property
    def speed(self):return self.speeds[self.stage]
    def add(self,count,success):
        self.n+=int(count);self.ok+=int(success)
        if self.n<self.window:return False
        self.last_rate=self.ok/max(self.n,1);self.n=self.ok=0
        if self.last_rate>=self.threshold and self.stage<len(self.speeds)-1:
            self.stage+=1;return True
        return False
