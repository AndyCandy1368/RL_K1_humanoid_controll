import torch
from recovery_core import initial_state,phase_features,transition
from jump_core import transplant_actor

def test(mode):
    dt=.02;s=initial_state(1,'cpu');x=1.5;fx=[x,x];s['last_ground_x'][:]=torch.tensor([fx]);s['prev_ground'][:]=True;s['min_z'][:]=.78
    for i in range(220):
        x+=.013;g=[True,True];h=[0.,0.];vx=.65;y=0.;z=.76
        if mode=='gait':
            side=(i//12)%2
            if i%12<10:g[side]=False;h[side]=.07
            else:fx[side]=x+.10
        elif mode=='held':g=[True,False];h=[0.,.35]
        elif mode=='speed':vx=2.1
        elif mode=='lane':y=.43
        elif mode=='low':z=.44
        r=torch.tensor([[x,y,z]]);f=torch.tensor([[[fx[0],y+.11,h[0]],[fx[1],y-.11,h[1]]]])
        s.update(transition(s,r,f,f[:,:,2],f[:,:,0]-.05,torch.tensor([g]),torch.tensor([False]),torch.tensor([[0.,0.,-1.]]),torch.tensor([[vx,0.,0.]]),torch.zeros(1,3),torch.zeros(1),dt))
        if s['success'] or s['failure']:break
    if mode=='gait':assert s['success'] and s['best_alt']>=4 and s['best_steps']>=150 and s['best_distance']>=1.5, s
    else:assert not s['success'],mode
    if mode in ('low','lane'):assert s['failure']
    if mode=='held':assert s['held_leg']>0 and s['foot_excess']>0
    if mode=='speed':assert s['overspeed']>0 and s['speed']<.5

for m in ('gait','stand','held','speed','lane','low'):test(m)
print('PASS: true alternating gait; reject static, held leg, overspeed, lane and low')
# Clock continuity across independent episode reset.
assert torch.allclose(phase_features(torch.tensor([1.22]),torch.tensor([0]),.02),phase_features(torch.tensor([0.]),torch.tensor([61]),.02),atol=1e-6)
print('PASS: preserved gait clock at RSI handoff')
class Actor(torch.nn.Module):
    def __init__(self,n):super().__init__();self.mlp=torch.nn.Sequential(torch.nn.Linear(n,32),torch.nn.ELU(),torch.nn.Linear(32,23))
a=Actor(80);b=Actor(86);transplant_actor(b,a.state_dict());x=torch.randn(16,80);assert torch.allclose(a.mlp(x),b.mlp(torch.cat((x,torch.randn(16,6)),1)),atol=1e-6)
print('PASS: walking 80 -> recovery 86 warm start preserves output')
