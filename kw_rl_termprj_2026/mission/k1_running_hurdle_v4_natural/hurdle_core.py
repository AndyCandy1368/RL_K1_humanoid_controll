"""Pure tensor progression, no flight or jump requirement."""
import torch
HEIGHTS=(.03,.05,.08,.11,.143)
THICKNESS=.10
FIRST=2.5

def initial(n,device):
    f=lambda:torch.zeros(n,device=device)
    b=lambda:torch.zeros(n,dtype=torch.bool,device=device)
    return dict(count=torch.zeros(n,dtype=torch.long,device=device),clean_count=f(),contact=b(),segment_contact=b(),contact_s=f(),pass_event=f(),clean_event=f(),clearance=f(),collision=f(),foot_lane=b(),started=b(),segment_s=f(),segment_vx_sum=f(),segment_steps=f(),done_time=f())

def observation(s,root,feet,yaw,height,centers):
    front=centers[s['count'].clamp_max(2)]-THICKNESS/2
    # When all hurdles have passed, zero height and behind-range distances.
    done=s['count']==3
    distances=lambda x:torch.where(done,torch.full_like(x,-2.),(front-x).clamp(-2,2))
    return torch.stack((distances(root[:,0]),torch.atan2(-torch.sin(yaw),torch.cos(yaw)),torch.where(done,0.,height),torch.where(done,0.,torch.full_like(height,THICKNESS)),distances(feet[:,0,0]),distances(feet[:,1,0])),-1)

def update(s,root,feet,bottom,lo,hi,hit,vel,height,centers,dt):
    n=s['count']; active=n<3
    center=centers[n.clamp_max(2)]; front=center-THICKNESS/2; far=center+THICKNESS/2
    finite=torch.isfinite(torch.cat((root,feet.flatten(1),bottom,lo,hi,vel),1)).all(1)
    lane=(feet[:,:,1].abs()>.55).any(1)&active
    s['foot_lane']|=lane
    s['contact']|=hit
    s['segment_contact']|=hit&active
    s['contact_s']+=hit.float()*dt
    s['started']|=root[:,0]>=centers[0]-.75
    timing=s['started']&active
    s['segment_s']+=timing.float()*dt
    s['segment_vx_sum']+=torch.nan_to_num(vel[:,0])*timing
    s['segment_steps']+=timing
    # Both complete foot collision envelopes must be behind the hurdle at once.
    passed=active&finite&~lane&~s['foot_lane']&(root[:,0]>far)&(lo>far[:,None]+.015).all(1)
    clean=passed&~s['segment_contact']
    s['pass_event']=passed.float()/dt; s['clean_event']=clean.float()/dt
    s['clean_count']+=clean.float()
    s['segment_contact']&=~passed
    s['count']=n+passed.long()
    s['done_time']=torch.where(passed&(s['count']==3),s['segment_s'],s['done_time'])
    # Only shape a lifted foot approaching the hurdle, saturate at 3 cm clearance.
    near=(hi>front[:,None]-.28)&(lo<far[:,None]+.05)
    lift=(bottom>.025)&near&active[:,None]&finite[:,None]
    shortfall=(height[:,None]+.03-bottom).clamp_min(0.)
    score=torch.exp(-(shortfall/.055).square())
    s['clearance']=torch.nan_to_num((score*lift).sum(1),nan=0.)
    s['collision']=hit.float()
    return s['foot_lane']|~finite

def advancement(streak,success,levels,last):
    # Two consecutive successful or failed episodes per environment.
    new=torch.where(success,streak.clamp_min(0)+1,streak.clamp_max(0)-1)
    up=(new>=2)&(levels<last)
    down=(new<=-2)&(levels>0)
    new=torch.where((new.abs()>=2),torch.zeros_like(new),new)
    return new,up,down
