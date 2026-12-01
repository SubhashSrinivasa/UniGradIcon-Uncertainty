"""Check the same conventions and gradient path on an available accelerator."""
import pytest
import torch
from icon_registration import LNCC

from unigradicon_uncertainty.core import GaussianSmoother, identity_map, sample_map, warp, voxel_factors
from unigradicon_uncertainty.data import synthetic_pair
from unigradicon_uncertainty.head import ScaleHead, head_features, train_step


@pytest.mark.parametrize("device",["mps","cuda"])
def test_accelerator_translation_seed_zero_and_gradient(device):
    available = torch.backends.mps.is_available() if device=="mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device} unavailable")
    shape = (8,9,10)
    phi = identity_map(shape,device)
    smoother = GaussianSmoother(.8).to(device)
    moving = torch.rand(1,1,*shape,device=device)
    zero,delta = sample_map(phi,0,smoother,torch.Generator(device=device).manual_seed(1))
    assert torch.equal(phi,zero)
    assert torch.equal(warp(moving,phi),warp(moving,zero))
    a,_ = sample_map(phi,.3,smoother,torch.Generator(device=device).manual_seed(9))
    b,_ = sample_map(phi,.3,smoother,torch.Generator(device=device).manual_seed(9))
    assert torch.equal(a,b)
    for c in range(3):
        ramp = phi[:,c:c+1]*voxel_factors(phi)[:,c:c+1]
        shifted = phi.clone()
        shifted[:,c] += 1/(shape[c]-1)
        torch.testing.assert_close(warp(ramp,shifted),(ramp+1).clamp_max(shape[c]-1),atol=1e-5,rtol=1e-5)
    pair = synthetic_pair(shape,device)
    head = ScaleHead(hidden=2).to(device)
    optimizer = torch.optim.Adam(head.parameters(),lr=.001)
    row = train_step(head,optimizer,pair,head_features(pair),smoother,LNCC(2),
                     torch.Generator(device=device).manual_seed(1),beta=0)
    assert row["gradients_finite"] and row["gradient_norm"]>0
