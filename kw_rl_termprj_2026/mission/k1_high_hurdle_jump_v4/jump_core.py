"""Pure torch geometry, reward state, and checkpoint migration (no simulator imports)."""
import torch

HEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
TARGET_LEVEL = len(HEIGHTS)-1
THICKNESS = 0.10
CENTER = 0.95  # relative to spawn, metres
LANE_HALF = 0.596


def features(root, feet, yaw, height):
    # Six quantities, always in this order; relative forward distance in course frame.
    return torch.stack(((CENTER-THICKNESS/2-root[:,0]).clamp(-2,2),
                        torch.atan2(-torch.sin(yaw),torch.cos(yaw)), height,
                        torch.full_like(height, THICKNESS),
                        (CENTER-THICKNESS/2-feet[:,0,0]).clamp(-2,2),
                        (CENTER-THICKNESS/2-feet[:,1,0]).clamp(-2,2)), -1)


def transplant_actor(actor, old_state):
    """Keep old network function at initialization: new input columns are zero."""
    new = actor.state_dict()
    if set(new) != set(old_state):
        raise ValueError(f'Actor state keys differ: {set(new)^set(old_state)}')
    expanded = 0
    for k, dst in new.items():
        src = old_state[k].to(device=dst.device, dtype=dst.dtype)
        if src.is_floating_point() and not torch.isfinite(src).all():
            raise ValueError(f'Nonfinite baseline tensor: {k}')
        if src.shape == dst.shape:
            dst.copy_(src)
        elif src.ndim == dst.ndim == 2 and src.shape[0] == dst.shape[0] and src.shape[1] == 80 and dst.shape[1] == 86:
            if k.startswith('mlp.'):
                dst.zero_(); expanded += 1
            elif not k.startswith('obs_normalizer.'):
                raise ValueError(f'Unexpected expanded tensor {k}')
            dst[:,:80].copy_(src)
        else:
            raise ValueError(f'Unexpected shape {k}: {tuple(src.shape)} -> {tuple(dst.shape)}')
    if expanded != 1:
        raise ValueError('Expected exactly one expanded MLP input matrix')
    actor.load_state_dict(new, strict=True)


def contact_update(history, prev, ever, duration, physics_dt):
    # Chronological physics samples [B,H], one bool per world per substep.
    preceding = torch.cat((prev[:,None], history[:,:-1]), dim=1)
    starts = (history & ~preceding).sum(1).float()
    seconds = history.sum(1).float() * physics_dt
    return history[:,-1], ever | history.any(1), duration + seconds, starts, seconds


def geom_extents(rotation, size, types, rbound):
    # Half extent along world x/z of primitive collision shapes.
    # MuJoCo type values: sphere=2,capsule=3,ellipsoid=4,cylinder=5,box=6.
    v=rotation[..., [0,2], :].abs()
    a=v[...,2].clamp(0.,1.)
    rad=size[...,0,None]; half=size[...,1,None]
    out=rbound[...,None].expand_as(a)
    out=torch.where((types==2)[...,None],rad,out)
    out=torch.where((types==3)[...,None],rad+half*a,out)
    out=torch.where((types==4)[...,None],((v*size[...,None,:]).square().sum(-1)).sqrt(),out)
    out=torch.where((types==5)[...,None],rad*(1-a.square()).clamp_min(0).sqrt()+half*a,out)
    out=torch.where((types==6)[...,None],(v*size[...,None,:]).sum(-1),out)
    return out



def _v3_transition(s,root,feet,bottom,lo,hi,ground,hit,gravity,vel,ang,height,dt):
    """Phase 0 approach, 1 flight, 2 recovery. One valid flight across the obstacle."""
    front=CENTER-THICKNESS/2; far=CENTER+THICKNESS/2
    finite=torch.isfinite(torch.cat((root,feet.flatten(1),bottom,lo,hi,gravity,vel,ang),1)).all(1)
    failed=~finite|(root[:,2]<.45)|(gravity[:,2]>-.342)|(root[:,1].abs()>.42)|(feet[:,:,1].abs()>.516).any(1)
    # No obstacle contact at any point, including hands. Count collisions separately.
    ever=s['collision']|hit
    failed|=ever
    air=~ground.any(1)
    near=(root[:,0]>front-.72)&(root[:,0]<front+.03)
    # Require takeoff from the approach side, with positive vertical motion.
    start=(s['phase']==0)&near&air&(vel[:,2]>.12)&(hi<front+.04).all(1)&~failed
    in_flight=(s['phase']==1)|start
    flight_steps=torch.where(in_flight&air,s['flight_steps']+1,0)
    max_flight=torch.maximum(s['max_flight'],flight_steps)
    takeoff=s['takeoff']|(in_flight&(flight_steps>=round(.06/dt)))
    # The same uninterrupted flight must span the obstacle. A premature touchdown fails.
    over=(hi>front)&(lo<far)
    clear_seen=s['clear_seen']|(in_flight[:,None]&air[:,None]&over&(bottom>=height[:,None]+.01))
    passed=(lo>far+.025).all(1)&(root[:,0]>far+.05)
    crossed_now=in_flight&air&takeoff&passed&clear_seen.all(1)&~failed
    crossed=s['crossed']|crossed_now
    failed|=in_flight&~air&~crossed
    landed_now=in_flight&ground.any(1)&crossed&passed&~failed
    landed=s['landed']|landed_now
    phase=torch.where(start,1,s['phase']); phase=torch.where(landed_now,2,phase)
    stable=(phase==2)&passed&(gravity[:,2]<-.85)&(root[:,2]>.55)&(ang.norm(dim=1)<3.)&(vel[:,0]>.05)&~failed
    hold=torch.where(stable,s['hold']+1,0)
    success=(hold>=round(.5/dt))&(root[:,0]>far+.25)&~failed
    # Preserve the original success definition. Give dense stabilization feedback
    # BEFORE the hard recovery gate is satisfied.
    after_cross=crossed & ~failed
    recovery_zone=(phase==2)&~failed
    tilt=(1.+gravity[:,2]).clamp(0.,2.)
    omega=ang.norm(dim=1)
    stable_pose=torch.exp(-4.*tilt-0.35*omega.square())
    target_height=0.78
    posture_height=torch.exp(-((root[:,2]-target_height)/.14).square())
    slow_vertical=torch.exp(-(vel[:,2]/.45).square())
    track=torch.exp(-((vel[:,0]-.45)/.40).square()- (vel[:,1]/.25).square())
    # Flight orientation and lateral angular velocity are penalized softly, not terminated.
    flight_posture=(in_flight&air&~failed).float()*stable_pose
    # Avoid rewarding arbitrarily high jumps: 10 cm extra clearance is enough.
    excessive=((bottom.amin(1)-height-.10)/.35).clamp(0.,2.)
    max_hold=torch.maximum(s.get('max_hold',torch.zeros_like(hold)),hold)
    landing_tilt=torch.where(landed_now, torch.acos((-gravity[:,2]).clamp(-1,1))*180./torch.pi, s.get('landing_tilt',torch.zeros_like(tilt)))
    landing_vz=torch.where(landed_now,vel[:,2].abs(),s.get('landing_vz',torch.zeros_like(tilt)))
    # Landing preparation only once both feet are clear of the far edge.
    # A modest forward foot placement is a heuristic, not a COM capture-point solver.
    descending=after_cross&in_flight&air&passed&(vel[:,2]<0)&(bottom.amin(1)<.35)
    leg_reach=root[:,2,None]-bottom
    reach_score=torch.exp(-((leg_reach-.70)/.16).square()).mean(1)
    target_dx=(.12+.08*(vel[:,0]-.65).clamp(0.,2.)).clamp(.12,.28)
    placement_score=torch.exp(-((feet[:,:,0]-root[:,0,None]-target_dx[:,None])/.22).square()).mean(1)
    landing_ready=descending.float()*(.65*reach_score+.35*placement_score)
    # Touchdown event: reduce downward approach speed without rewarding contact spam.
    landing_impact=landed_now.float()*((-vel[:,2]).clamp(0.,5.)/3.).square()/dt
    # Dense loss before the 0.45 m termination. Do not demand locked knees.
    collapse=((.66-root[:,2]).clamp(0.,.30)/.21).square()*recovery_zone.float()
    sinking=((-vel[:,2]).clamp(0.,4.)/3.)*recovery_zone.float()
    support_height=recovery_zone.float()*ground.any(1).float()*torch.exp(-((root[:,2]-.73)/.16).square())
    # Height minima measured from first touchdown, including the terminal step.
    prior_min=s.get('min_landing_z',torch.zeros_like(root[:,2]))
    min_landing_z=torch.where(landed_now,root[:,2],torch.where(s['landed'],torch.minimum(prior_min,root[:,2]),prior_min))
    low_failure=failed&(root[:,2]<.45)
    # Shaping is spatially/phase gated; no incentive to keep jumping in place.
    pre=(phase==0)&(root[:,0]<front+.05)
    approach=pre&~near
    lift_zone=(pre&near)|((phase==1)&~crossed)
    min_z=bottom.amin(1).clamp_min(0.)
    peak=torch.maximum(s['peak_height'],min_z)
    peak_gain=(torch.minimum(peak,height+.10)-torch.minimum(s['peak_height'],height+.10)).clamp(0,.12)
    lift=lift_zone.float()*(min_z/(height+.06)).clamp(0,1)
    clearance=(bottom/(height[:,None]+.04)).clamp(0,1).amin(1)*in_flight*air*~crossed
    return dict(phase=phase,collision=ever,flight_steps=flight_steps,max_flight=max_flight,takeoff=takeoff,
        clear_seen=clear_seen,crossed=crossed,landed=landed,hold=hold,success=success,failure=failed,peak_height=peak,
        approach=approach.float()*torch.exp(-((vel[:,0]-.65)/.35).square()),
        progress=(pre|in_flight|(phase==2)).float()*vel[:,0].clamp(-.5,1.2),
        launch=(pre&near).float()*vel[:,2].clamp(0,1.6),lift=lift,clearance=clearance,
        peak_gain=peak_gain*lift_zone/dt,
        event=(3*(takeoff&~s['takeoff']).float()+10*crossed_now.float()*(~s['crossed'])+5*landed_now.float())/dt,
        recovery=recovery_zone.float()*(.20*stable_pose+.40*posture_height+.25*slow_vertical+.15*track),
        recovery_progress=(hold>s.get('max_hold',torch.zeros_like(hold))).float()*recovery_zone/dt,
        flight_posture=flight_posture,
        excess_height=excessive*in_flight.float()*air.float(),
        post_cross_spin=after_cross.float()*omega.clamp(0.,8.).square()/16.,
        post_cross_tilt=after_cross.float()*tilt,
        post_land_vertical=recovery_zone.float()*vel[:,2].abs().clamp(0.,2.),
        max_hold=max_hold,landing_tilt=landing_tilt,landing_vz=landing_vz,
        landing_ready=landing_ready,landing_impact=landing_impact,collapse=collapse,sinking=sinking,
        support_height=support_height,min_landing_z=min_landing_z,low_failure=low_failure,
        finish=success.float()/dt,fall=failed.float()/dt)


# V4: same physical transition and observation shape as V3. No early reset at
# the old success gate. Require a sustained, measurable walking sequence.
WALK_SECONDS = 3.0
WALK_DISTANCE = 1.5
WALK_ALTERNATIONS = 4


def walking_state(n, device):
    def z(*shape, dtype=torch.float32):
        return torch.zeros((n,*shape),device=device,dtype=dtype)
    return dict(touched=z(2,dtype=torch.bool), prev_ground=z(2,dtype=torch.bool),
                air_steps=z(2,dtype=torch.long), last_ground_x=z(2),
                walk_ready=z(dtype=torch.bool), walk_steps=z(dtype=torch.long),
                best_walk_steps=z(dtype=torch.long), walk_start_x=z(),
                walk_distance=z(), best_walk_distance=z(),
                last_touch=z(dtype=torch.long), alternations=z(dtype=torch.long),
                best_alternations=z(dtype=torch.long), max_post_foot=z(),
                min_walk_credit=z(dtype=torch.long), recovery_credit=z(dtype=torch.long))


def transition(s,root,feet,bottom,lo,hi,ground,hit,gravity,vel,ang,height,dt):
    out=_v3_transition(s,root,feet,bottom,lo,hi,ground,hit,gravity,vel,ang,height,dt)
    old=walking_state(root.shape[0],root.device)
    old.update({k:s[k] for k in old.keys() if k in s})
    zone=(out['phase']==2)&~out['failure']
    first=out['landed']&~s['landed']
    touched=old['touched']|(zone[:,None]&ground)
    both=touched.all(1)
    new_both=both&~old['touched'].all(1)&zone
    # Air time counts only after touchdown, with no contact chatter credit.
    air_steps=torch.where(zone[:,None]&~ground,old['air_steps']+1,0)
    rising=zone[:,None]&ground&~old['prev_ground']&~first[:,None]
    step_dx=feet[:,:,0]-old['last_ground_x']
    valid_touch=rising&old['touched']&(old['air_steps']>=round(.06/dt))&(old['air_steps']<=round(.5/dt))&(step_dx>=.04)
    last_ground_x=torch.where(ground|first[:,None],feet[:,:,0],old['last_ground_x'])
    # Latch the original recovery milestone (reward/diagnostic, not terminal).
    ready=old['walk_ready']|(out['success']&both)
    # Use the actual sole height; tolerate normal swing, penalize only excess.
    foot_height=bottom.clamp_min(0.)
    max_foot=foot_height.amax(1)
    gap=(foot_height[:,0]-foot_height[:,1]).abs()
    swing_limit=.23
    # Walk window: consecutive stable samples after the original recovery gate.
    # Require at least one support foot (walking, not another jump), forward
    # speed in a modest range, and no prolonged held-up leg.
    stable=zone&ready&both&(out['hold']>0)&ground.any(1)&(max_foot<=swing_limit)&(air_steps.amax(1)<=round(.5/dt))&(vel[:,0]>=.15)&(vel[:,0]<=1.2)&(vel[:,1].abs()<=.35)
    new_window=stable&(old['walk_steps']==0)
    walk_steps=torch.where(stable,old['walk_steps']+1,0)
    walk_start_x=torch.where(new_window,root[:,0],old['walk_start_x'])
    walk_distance=torch.where(stable,(root[:,0]-walk_start_x).clamp_min(0.),0.)
    # Exactly one new touchdown at a time. Consecutive same-foot events do not
    # count; first touchdown only seeds the alternation counter.
    single=valid_touch.sum(1)==1
    side=torch.where(valid_touch[:,0],1,2)
    eligible=stable&~new_window&single
    alternating=eligible&(old['last_touch']!=0)&(old['last_touch']!=side)
    last_touch=torch.where(stable&~new_window,old['last_touch'],0)
    last_touch=torch.where(eligible,side,last_touch)
    alternations=torch.where(stable&~new_window,old['alternations']+alternating.long(),0)
    best_alt=torch.maximum(old['best_alternations'],alternations)
    best_steps=torch.maximum(old['best_walk_steps'],walk_steps)
    best_dist=torch.maximum(old['best_walk_distance'],walk_distance)
    success=stable&(walk_steps>=round(WALK_SECONDS/dt))&(walk_distance>=WALK_DISTANCE)&(alternations>=WALK_ALTERNATIONS)
    # Dense and capped milestone shaping. One-time new progress, no repeated
    # bonuses for oscillating contacts or deliberately restarting the window.
    walk_credit=torch.maximum(old['min_walk_credit'],walk_steps.clamp_max(round(WALK_SECONDS/dt)))
    rec_credit=torch.maximum(old['recovery_credit'],out['hold'].clamp_max(round(.5/dt)))
    alt_gain=(best_alt.clamp_max(WALK_ALTERNATIONS)-old['best_alternations'].clamp_max(WALK_ALTERNATIONS)).clamp_min(0)
    # Suppress excessive leg height ONLY after the obstacle is cleared and landed.
    foot_excess=((max_foot-.15).clamp(0,.6)/.15).square()
    height_asym=((gap-.12).clamp(0,.6)/.15).square()
    long_swing=((air_steps.amax(1)*dt-.32).clamp(0.,.7)/.25).square()
    # Absolute lane plus relative foot placement; free normal-width gait.
    lane=((feet[:,:,1].abs().amax(1)-.28).clamp(0,.5)/.20).square()
    tracking=torch.exp(-((vel[:,0]-.65)/.35).square()-(vel[:,1]/.25).square())
    # Once recovery is achieved, reduce the dense stationary-recovery reward.
    # Keep the larger recovery shaping until the old milestone is attained.
    out['recovery']=out['recovery']*torch.where(ready,.2,1.)
    out['support_height']=out['support_height']*torch.where(ready,.25,1.)
    out.update(touched=touched,prev_ground=ground&zone[:,None],air_steps=air_steps,last_ground_x=last_ground_x,
        walk_ready=ready,walk_steps=walk_steps,best_walk_steps=best_steps,walk_start_x=walk_start_x,
        walk_distance=walk_distance,best_walk_distance=best_dist,last_touch=last_touch,alternations=alternations,
        best_alternations=best_alt,max_post_foot=torch.where(zone,torch.maximum(old['max_post_foot'],max_foot),old['max_post_foot']),
        min_walk_credit=walk_credit,recovery_credit=rec_credit,
        foot_excess=zone.float()*foot_excess,foot_asymmetry=zone.float()*height_asym,
        held_leg=zone.float()*long_swing,post_foot_lane=zone.float()*lane,
        both_touch_event=new_both.float()/dt,alternate_event=alt_gain.float()/dt,
        walk_tracking=zone.float()*tracking,walk_time=zone.float()*ready.float(),walk_progress=(walk_credit-old['min_walk_credit']).float()/dt,
        recovery_progress=(rec_credit-old['recovery_credit']).float()/dt,
        success=success,finish=success.float()/dt)
    return out
