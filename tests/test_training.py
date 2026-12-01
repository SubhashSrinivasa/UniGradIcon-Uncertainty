import torch
from torch import nn
from icon_registration import FunctionFromVectorField, LNCC

from unigradicon_uncertainty.core import GaussianSmoother, identity_map, warp
from unigradicon_uncertainty.data import Pair, parameter_digest, synthetic_pair
from unigradicon_uncertainty.head import ScaleHead, gaussian_kl, head_features, train_step


def test_kl_reduction_and_prior_optimum():
    s = torch.full((1,3,4,5,6),.5,requires_grad=True)
    total,mean = gaussian_kl(s,.5)
    assert total.item() == mean.item() == 0
    s2 = torch.full_like(s,.25)
    total,mean = gaussian_kl(s2,.5)
    torch.testing.assert_close(total,mean*s.numel())
    assert mean > 0


def test_head_initialization_and_sampling_path_gradient():
    torch.manual_seed(1)
    pair = synthetic_pair((12,13,14))
    head = ScaleHead(hidden=4,initial_scale=.25)
    features = head_features(pair)
    scale = head(features)
    torch.testing.assert_close(scale,torch.full_like(scale,.25),atol=.001,rtol=0)
    # beta=0 proves the image path alone reaches the head through random draw,
    # smoothing, coordinate conversion, and the actual ICON warp.
    opt = torch.optim.Adam(head.parameters(),lr=.001)
    row = train_step(head,opt,pair,features,GaussianSmoother(.8),LNCC(2),
                     torch.Generator().manual_seed(1),beta=0)
    assert row["gradient_norm"]>1e-7
    assert row["gradients_finite"]
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())


def test_frozen_official_wrapper_unchanged_and_head_updates():
    class TinyDisplacement(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(2,3,3,padding=1)
        def forward(self,m,f):
            return .001*self.conv(torch.cat([m,f],dim=1))
    # This is a tiny synthetic frozen ICON model, not pretrained uniGradICON.
    pair = synthetic_pair((12,13,14))
    model = FunctionFromVectorField(TinyDisplacement())
    model.assign_identity_map(pair.moving.shape)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        phi0 = model(pair.moving,pair.fixed)(model.identity_map).detach()
    pair = Pair(pair.moving,pair.fixed,phi0,model,{})
    before = parameter_digest(model)
    head = ScaleHead(hidden=4)
    before_head = parameter_digest(head)
    optimizer = torch.optim.Adam(head.parameters(),lr=.001)
    features = head_features(pair)
    assert features.shape == (1,5,12,13,14)
    assert not features.requires_grad and not phi0.requires_grad
    g = torch.Generator().manual_seed(12)
    for _ in range(3):
        row = train_step(head,optimizer,pair,features,GaussianSmoother(1),LNCC(2),g,noise_samples=2)
        assert row["frozen_gradients_absent"] and row["gradients_finite"]
    assert parameter_digest(model)==before
    assert parameter_digest(head)!=before_head
    assert all(p.grad is None for p in model.parameters())
