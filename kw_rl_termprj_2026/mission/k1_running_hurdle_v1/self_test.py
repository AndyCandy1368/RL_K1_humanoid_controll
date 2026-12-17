import torch
import hurdle_core as hc
from transfer import transplant_actor,geom_extents
from centerline import lateral_command
from run_core import initial,update,results

def main():
    n=4;s=hc.initial(n,'cpu');centers=torch.tensor([2.5,4.444,6.388]);h=torch.full((n,),.143);vel=torch.tensor([[2.,0.,0.]]*n)
    for c in centers:
        root=torch.tensor([[float(c)+.4,0.,.8]]*n);feet=torch.zeros(n,2,3);feet[:,:,0]=c+.25;feet[:,:,2]=.08
        lo=feet[:,:,0]-.10;hi=feet[:,:,0]+.10;bottom=feet[:,:,2]-.04
        lo[1,0]=centers[0]-.1 # one foot not fully passed
        feet[2,0,1]=.56 # invalid detour
        hit=torch.tensor([False,False,False,True])
        hc.update(s,root,feet,bottom,lo,hi,hit,vel,h,centers,.02)
    assert s['count'].tolist()==[3,0,0,3],s['count']
    assert s['clean_count'].tolist()==[3,0,0,0]
    assert s['contact'].tolist()==[False,False,False,True]
    assert s['foot_lane'].tolist()==[False,False,True,False]
    assert hc.observation(s,root,feet,torch.zeros(n),h,centers).shape==(4,6)
    assert hc.observation(s,root,feet,torch.zeros(n),h,centers)[0,2]==0
    hc.update(s,root,feet,bottom,lo,hi,hit,vel,h,centers,.02)
    assert s['pass_event'][0]==0 and s['count'][0]==3
    st,up,down=hc.advancement(torch.tensor([1,-1,1,-1]),torch.tensor([True,False,True,False]),torch.tensor([0,2,4,0]),4)
    assert up.tolist()==[True,False,False,False] and down.tolist()==[False,True,False,False]
    class Actor(torch.nn.Module):
        def __init__(self,d):
            super().__init__();self.mlp=torch.nn.Sequential(torch.nn.Linear(d,8),torch.nn.ELU(),torch.nn.Linear(8,23));self.obs_normalizer=torch.nn.Module();self.obs_normalizer.register_buffer('mean',torch.zeros(1,d))
        def forward(self,x):return self.mlp(x-self.obs_normalizer.mean)
    a,b=Actor(80),Actor(86);a.obs_normalizer.mean.normal_();transplant_actor(b,a.state_dict());x=torch.randn(7,80);extra=torch.randn(7,6)
    assert torch.allclose(a(x),b(torch.cat((x,extra),1)),atol=1e-6)
    assert b.mlp[0].weight[:,80:].abs().max()==0
    y=lateral_command(torch.tensor([.2,-.2]),torch.zeros(2),torch.zeros(2),torch.full((2,),2.));assert y[0]<0 and y[1]>0
    print('[PASS] three ordered crossings, incomplete foot crossing, detour, collision/clean distinction, no repeat event, curriculum, 80->86 actor transfer, centerline')
if __name__=='__main__':main()
