import torch
from jump_core import _v3_transition as transition, CENTER, THICKNESS, transplant_actor

def run(mode):
    B=1; dt=.02
    def z(*s,dtype=torch.float32):return torch.zeros((B,*s),dtype=dtype)
    s=dict(phase=z(dtype=torch.long),collision=z(dtype=torch.bool),flight_steps=z(dtype=torch.long),max_flight=z(dtype=torch.long),takeoff=z(dtype=torch.bool),clear_seen=z(2,dtype=torch.bool),crossed=z(dtype=torch.bool),landed=z(dtype=torch.bool),hold=z(dtype=torch.long),success=z(dtype=torch.bool),failure=z(dtype=torch.bool),peak_height=z())
    def step(x, foot_x, foot_z, grounded, hit=False, vx=.65, vz=.2):
        root=torch.tensor([[x,0.,.78]])
        feet=torch.tensor([[[foot_x[0],.12,foot_z[0]],[foot_x[1],-.12,foot_z[1]]]])
        bottom=feet[:,:,2]; lo=feet[:,:,0]-.05; hi=feet[:,:,0]+.05
        s.update(transition(s,root,feet,bottom,lo,hi,torch.tensor([grounded]),torch.tensor([hit]),torch.tensor([[0.,0.,-1.]]),torch.tensor([[vx,0.,vz]]),torch.zeros(1,3),torch.tensor([.35]),dt))
    step(.4,[.4,.4],[0.,0.],[True,True]); assert not s['takeoff']
    step(.65,[.65,.65],[.1,.1],[False,False]); assert s['phase']==1
    step(.8,[.8,.8],[.37,.37],[False,False]); assert not s['takeoff']
    if mode=='premature':
        step(.83,[.83,.83],[0.,0.],[True,False]); assert s['failure'] and not s['success'];return
    step(.95,[.95,.95],[.39,.39],[False,False],hit=mode=='collision')
    if mode=='collision': assert s['failure'] and not s['success'];return
    assert s['takeoff'] and s['clear_seen'].all()
    step(1.16,[1.16,1.16],[.2,.2],[False,False]); assert s['crossed']; assert s['event']>0
    step(1.17,[1.17,1.17],[.19,.19],[False,False]); assert s['event']==0
    step(1.18,[1.18,1.18],[0.,0.],[True,True]); assert s['landed'] and s['phase']==2
    for _ in range(26): step(1.4,[1.4,1.4],[0.,0.],[True,True],vz=0.)
    assert s['success'] and not s['failure']
for mode in ('success','premature','collision'):run(mode)
# Standing/stepping over without a recorded flight cannot satisfy crossing.
print('PASS: continuous takeoff/clearance, crossing, no repeated event, landing, premature touchdown, obstacle collision')
class Actor(torch.nn.Module):
    def __init__(self,n):
        super().__init__(); self.mlp=torch.nn.Sequential(torch.nn.Linear(n,32),torch.nn.ELU(),torch.nn.Linear(32,23))
a=Actor(80); b=Actor(86);transplant_actor(b,a.state_dict());x=torch.randn(16,80);assert torch.allclose(a.mlp(x),b.mlp(torch.cat((x,torch.randn(16,6)),1)),atol=1e-6)
print('PASS: 80 -> 86 warm start preserves actor output')

# A landed but unstable robot receives recovery shaping without false success.
s=dict(phase=torch.tensor([2]),collision=torch.tensor([False]),flight_steps=torch.tensor([0]),max_flight=torch.tensor([10]),takeoff=torch.tensor([True]),clear_seen=torch.tensor([[True,True]]),crossed=torch.tensor([True]),landed=torch.tensor([True]),hold=torch.tensor([0]),success=torch.tensor([False]),failure=torch.tensor([False]),peak_height=torch.tensor([.5]),max_hold=torch.tensor([0]))
root=torch.tensor([[1.4,0.,.69]]); feet=torch.tensor([[[1.4,.12,.0],[1.4,-.12,.0]]]); bottom=feet[:,:,2]; lo=feet[:,:,0]-.05; hi=feet[:,:,0]+.05
def recovery_case(g,omega):
    return transition(s,root,feet,bottom,lo,hi,torch.tensor([[True,True]]),torch.tensor([False]),torch.tensor([g]),torch.tensor([[.45,0.,0.]]),torch.tensor([omega]),torch.tensor([.35]),.02)
bad=recovery_case([.65,0.,-.76],[0.,4.,0.]); good=recovery_case([0.,0.,-1.],[0.,0.,0.]); assert bad['recovery']>0 and not bad['success'] and not bad['failure']; assert good['recovery']>bad['recovery'] and good['recovery_progress']>0 and bad['recovery_progress']==0
assert bad['post_cross_spin']>good['post_cross_spin'] and bad['post_cross_tilt']>good['post_cross_tilt']
print('PASS: dense recovery before hard success, improved posture receives higher reward')

# New rewards: after a valid landing, vertical collapse must be worse than support.
def impact_case(z,vz,grounded=True,already_landed=True):
    ss=dict(s)
    ss['phase']=torch.tensor([2 if already_landed else 1]); ss['landed']=torch.tensor([already_landed])
    rr=torch.tensor([[1.4,0.,z]])
    return transition(ss,rr,feet,bottom,lo,hi,torch.tensor([[grounded,grounded]]),torch.tensor([False]),torch.tensor([[0.,0.,-1.]]),torch.tensor([[.65,0.,vz]]),torch.zeros(1,3),torch.tensor([.35]),.02)
fast=impact_case(.58,-2.5); stable=impact_case(.73,0.)
assert fast['collapse']>stable['collapse'] and fast['sinking']>stable['sinking'] and fast['support_height']<stable['support_height']
assert impact_case(.72,-3.4,already_landed=False)['landing_impact']>impact_case(.72,-1.5,already_landed=False)['landing_impact']
assert impact_case(.72,-3.4)['landing_impact']==0
assert impact_case(.44,-2.)['failure'] and impact_case(.44,-2.)['low_failure']
# Preparation is active only in descending flight after crossing, not while grounded.
assert impact_case(.72,-2.,grounded=False,already_landed=False)['landing_ready']>0
assert impact_case(.72,-2.)['landing_ready']==0
print('PASS: landing preparation gate, one-time impact penalty, vertical collapse shaping, unchanged low termination')

# V4 must reject standing and one-leg support, and accept genuine alternating
# synthetic contacts only after the old V3 recovery milestone.
from jump_core import transition as v4, walking_state

def walk_case(mode):
    ss={k:v.clone() for k,v in s.items()}; ss.update(walking_state(1,'cpu'))
    ss['hold']=torch.tensor([25]); ss['max_hold']=torch.tensor([25]); ss['walk_ready']=torch.tensor([False])
    x=1.5
    def tick(g,h,fx):
        nonlocal x
        x+=.013
        rr=torch.tensor([[x,0.,.75]])
        ff=torch.tensor([[[fx[0],.12,h[0]],[fx[1],-.12,h[1]]]])
        bb=ff[:,:,2]
        ss.update(v4(ss,rr,ff,bb,ff[:,:,0]-.05,ff[:,:,0]+.05,torch.tensor([g]),torch.tensor([False]),torch.tensor([[0.,0.,-1.]]),torch.tensor([[.65,0.,0.]]),torch.zeros(1,3),torch.tensor([.35]),.02))
    tick([True,True],[0.,0.],[x,x]); assert ss['walk_ready'] and not ss['success']
    if mode=='stand':
        for _ in range(180): tick([True,True],[0.,0.],[x,x])
        assert not ss['success'] and ss['best_alternations']==0
    elif mode=='held':
        for _ in range(180): tick([True,False],[0.,.35],[x,x])
        assert not ss['success'] and ss['held_leg']>0 and ss['foot_excess']>0
    elif mode=='gait':
        fx=[x,x]
        for i in range(200):
            side=(i//10)%2
            g=[True,True]; h=[0.,0.]
            if i%10<8: g[side]=False; h[side]=.08
            else: fx[side]=x+.08
            tick(g,h,fx)
            if ss['success']: break
        assert ss['success'] and ss['alternations']>=4 and ss['walk_steps']>=150 and ss['walk_distance']>=1.5
for mode in ('stand','held','gait'): walk_case(mode)
print('PASS: V4 rejects static/held-leg false success; alternating gait requires 3s, 1.5m and 4 alternating contacts')
