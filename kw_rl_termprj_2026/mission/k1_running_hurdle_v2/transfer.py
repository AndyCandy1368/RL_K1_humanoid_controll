import torch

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



