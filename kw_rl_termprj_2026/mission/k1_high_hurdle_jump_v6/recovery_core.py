"""Recovery-only state machine. Pure torch; no simulator dependencies."""
import torch

TARGET_VX = .65
WALK_SECONDS = 3.
WALK_DISTANCE = 1.5
WALK_ALTERNATIONS = 4


def initial_state(n, device):
    def z(*shape, dtype=torch.float32):
        return torch.zeros((n,*shape),device=device,dtype=dtype)
    return dict(phase_offset=z(), initial_vx=z(), prev_ground=z(2,dtype=torch.bool),
                air_steps=z(2,dtype=torch.long), last_ground_x=z(2),
                steps=z(dtype=torch.long), ready=z(dtype=torch.bool), stable_steps=z(dtype=torch.long),
                best_steps=z(dtype=torch.long), start_x=z(), best_distance=z(),
                last_side=z(dtype=torch.long), alternations=z(dtype=torch.long), best_alt=z(dtype=torch.long),
                shaping_side=z(dtype=torch.long), shaping_alt=z(dtype=torch.long),
                credited_steps=z(dtype=torch.long), success=z(dtype=torch.bool), failure=z(dtype=torch.bool),
                root_lane=z(dtype=torch.bool), foot_lane=z(dtype=torch.bool), low=z(dtype=torch.bool),
                tilt_failure=z(dtype=torch.bool), collision=z(dtype=torch.bool),
                sum_vx=z(), sum_abs_vy=z(), sum_abs_y=z(), sum_track=z(), peak_foot=z(),
                sum_phase=z(), min_z=z())


def phase_features(offset, steps, dt, cycle=.6):
    angle=torch.remainder(offset+steps*dt,cycle)*(2*torch.pi/cycle)
    return torch.stack((angle.sin(),angle.cos()),-1)


def transition(s,root,feet,bottom,lo,ground,hit,gravity,vel,ang,yaw,dt):
    n=root.shape[0]
    finite=torch.isfinite(torch.cat((root,feet.flatten(1),bottom,lo,gravity,vel,ang,yaw[:,None]),1)).all(1)
    low=root[:,2]<.45; tilt_failure=gravity[:,2]>-.342
    root_lane=root[:,1].abs()>.42; foot_lane=(feet[:,:,1].abs()>.516).any(1)
    collision=s['collision']|hit
    fail=~finite|low|tilt_failure|root_lane|foot_lane|collision
    # No need to re-learn or detect a jump: the saved state was after both touchdown events.
    past=(lo>1.025).all(1)&(root[:,0]>1.05)
    foot_h=bottom.clamp_min(0.)
    max_foot=foot_h.amax(1)
    air=torch.where(~ground,s['air_steps']+1,0)
    rising=ground&~s['prev_ground']
    dx=feet[:,:,0]-s['last_ground_x']
    touchdown=rising&(s['air_steps']>=round(.06/dt))&(s['air_steps']<=round(.50/dt))&(dx>=.04)&(~fail[:,None])
    single=touchdown.sum(1)==1
    side=torch.where(touchdown[:,0],1,2)
    # Shaping alternations are available before the strict evaluation gate;
    # cap cumulative event reward to prevent farming.
    shape_alt=single&(s['shaping_side']!=0)&(s['shaping_side']!=side)
    shape_count=s['shaping_alt']+shape_alt.long()
    shape_gain=(shape_count.clamp_max(8)-s['shaping_alt'].clamp_max(8)).float()
    pose=(gravity[:,2]<-.85)&(root[:,2]>.55)&(ang.norm(dim=1)<3.)
    stable=~fail&past&pose&ground.any(1)&(max_foot<=.23)&(air.amax(1)<=round(.5/dt))&(vel[:,0]>=.15)&(vel[:,0]<=1.2)&(vel[:,1].abs()<=.35)
    new_window=stable&(s['stable_steps']==0)
    stable_steps=torch.where(stable,s['stable_steps']+1,0)
    start_x=torch.where(new_window,root[:,0],s['start_x'])
    distance=torch.where(stable,(root[:,0]-start_x).clamp_min(0.),0.)
    eligible=stable&~new_window&single
    alternate=eligible&(s['last_side']!=0)&(s['last_side']!=side)
    alt=torch.where(stable&~new_window,s['alternations']+alternate.long(),0)
    last_side=torch.where(stable&~new_window,s['last_side'],0)
    last_side=torch.where(eligible,side,last_side)
    success=stable&(stable_steps>=round(WALK_SECONDS/dt))&(distance>=WALK_DISTANCE)&(alt>=WALK_ALTERNATIONS)
    ready=s['ready']|(stable_steps>=round(.5/dt))
    credit=torch.maximum(s['credited_steps'],stable_steps.clamp_max(round(WALK_SECONDS/dt)))
    # Dense feedback from the first recovery step (not gated by success).
    speed=1./(1.+((vel[:,0]-TARGET_VX)/.55).square())
    center=torch.exp(-(root[:,1]/.24).square())
    heading=torch.exp(-2.*(1.-yaw.cos()))
    height=torch.exp(-((root[:,2]-.76)/.15).square())
    upright=torch.exp(-4.*(1.+gravity[:,2]).clamp(0.,2.))
    # Foot placement in heading-aligned robot frame, not world y only.
    rel=feet[:,:,:2]-root[:,None,:2]
    lat=-yaw.sin()[:,None]*rel[:,:,0]+yaw.cos()[:,None]*rel[:,:,1]
    width=lat[:,0]-lat[:,1]
    placement=torch.exp(-((width-.22)/.16).square()-(lat.mean(1)/.18).square())
    cycle=torch.remainder((s['phase_offset']+(s['steps']+1)*dt)/.6,1.)
    scheduled=torch.remainder(cycle[:,None]+root.new_tensor([0.,.5]),1.)<.55
    phase_match=(scheduled==ground).float().mean(1)
    # Gait cue starts gently even during braking. Stronger once speed is reasonable.
    gait_weight=(1.3/(vel[:,0].abs()+.3)).clamp(.25,1.)
    walk_progress=(credit-s['credited_steps']).float()/dt
    terms=dict(speed=speed,center=center,heading=heading,height=height,upright=upright,
       lateral_speed=(vel[:,1]/.35).square().clamp_max(9.),
       overspeed=((vel[:,0]-.85).clamp(0.,3.)/1.0).square(),
       foot_placement=placement,
       foot_lane_cost=((feet[:,:,1].abs().amax(1)-.28).clamp(0.,.5)/.20).square(),
       foot_excess=((max_foot-.15).clamp(0.,.6)/.15).square(),
       held_leg=((air.amax(1)*dt-.32).clamp(0.,.7)/.25).square(),
       spin=(ang.norm(dim=1)/3.).square().clamp_max(9.),
       vertical=(vel[:,2]/1.5).square().clamp_max(9.),
       collapse=((.66-root[:,2]).clamp(0.,.3)/.21).square(),
       gait=phase_match*gait_weight,alternating_event=shape_gain/dt,
       walk_progress=walk_progress, finish=success.float()/dt, fall=fail.float()/dt)
    terms={k:torch.nan_to_num(torch.where(fail,torch.zeros_like(v),v) if k!='fall' else v,nan=0.,posinf=0.,neginf=0.) for k,v in terms.items()}
    return dict(**terms,prev_ground=ground,air_steps=air,
       last_ground_x=torch.where(ground,feet[:,:,0],s['last_ground_x']),
       steps=s['steps']+1,ready=ready,stable_steps=stable_steps,best_steps=torch.maximum(s['best_steps'],stable_steps),
       start_x=start_x,best_distance=torch.maximum(s['best_distance'],distance),
       last_side=last_side,alternations=alt,best_alt=torch.maximum(s['best_alt'],alt),
       shaping_side=torch.where(single,side,s['shaping_side']),shaping_alt=shape_count,
       credited_steps=credit,success=success,failure=fail,low=low,tilt_failure=tilt_failure,
       root_lane=root_lane,foot_lane=foot_lane,collision=collision,
       sum_vx=s['sum_vx']+vel[:,0],sum_abs_vy=s['sum_abs_vy']+vel[:,1].abs(),sum_abs_y=s['sum_abs_y']+root[:,1].abs(),
       sum_track=s['sum_track']+speed,peak_foot=torch.maximum(s['peak_foot'],max_foot),
       sum_phase=s['sum_phase']+phase_match,min_z=torch.minimum(s['min_z'],root[:,2]))
