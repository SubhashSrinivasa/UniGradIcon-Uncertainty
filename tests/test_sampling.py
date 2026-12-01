import torch
from unigradicon_uncertainty.core import (
    GaussianSmoother, identity_map, jacobian_determinant, sample_map, warp, voxel_factors,
)

torch.set_num_threads(2)


def test_zero_scale_and_seed():
    phi = identity_map((8,9,10))
    moving = torch.rand(1,1,8,9,10)
    smoother = GaussianSmoother(1)
    g = torch.Generator().manual_seed(4)
    zero,delta = sample_map(phi,0,smoother,g)
    assert torch.equal(zero,phi)
    assert torch.count_nonzero(delta) == 0
    assert torch.equal(warp(moving,zero),warp(moving,phi))
    a,_ = sample_map(phi,.4,smoother,torch.Generator().manual_seed(8))
    b,_ = sample_map(phi,.4,smoother,torch.Generator().manual_seed(8))
    assert torch.equal(a,b)


def test_translation_axis_direction_scaling():
    shape = (7,9,11)  # unequal dimensions catch incorrect axis scaling
    phi = identity_map(shape)
    factors = voxel_factors(phi)
    for component in range(3):
        ramp = (phi[:,component:component+1]*factors[:,component:component+1]).clone()
        translated = phi.clone()
        translated[:,component] += 1 / (shape[component]-1)
        result = warp(ramp,translated)
        expected = (ramp + 1).clamp_max(shape[component]-1)
        torch.testing.assert_close(result,expected,atol=2e-6,rtol=1e-6)
        # Positive pull coordinate moves a bright object toward smaller output index.
        moving = torch.zeros(1,1,*shape)
        center = [3,4,5]
        moving[(0,0,*center)] = 1
        expected_center = center.copy()
        expected_center[component] -= 1
        assert warp(moving,translated)[(0,0,*expected_center)] > .999


def test_jacobian_identity_translation_affine_and_reflection():
    phi = identity_map((8,9,10))
    torch.testing.assert_close(jacobian_determinant(phi),torch.ones(1,7,8,9))
    translated = phi + torch.tensor([.1,-.2,.4]).reshape(1,3,1,1,1)
    torch.testing.assert_close(jacobian_determinant(translated),torch.ones(1,7,8,9))
    # Non-diagonal affine catches row/column and determinant-sign mistakes.
    matrix = torch.tensor([[1.2,.1,.2],[.2,.8,.1],[.1,.3,1.1]])
    affine = torch.einsum("ij,bjdhw->bidhw",matrix,phi)
    torch.testing.assert_close(jacobian_determinant(affine),torch.full((1,7,8,9),torch.linalg.det(matrix)),atol=2e-6,rtol=2e-6)
    reflected = phi.clone()
    reflected[:,0] = 1-phi[:,0]
    assert (jacobian_determinant(reflected)<0).all()


def test_mean_variance_and_spatial_dependence():
    # Batch independent small draws; broad assertions avoid brittle statistics.
    shape = (9,10,11)
    smoother = GaussianSmoother(.8)
    g = torch.Generator().manual_seed(36)
    noise = torch.randn((512,3,*shape),generator=g)
    draws = smoother(noise * .7)
    mean = draws.mean(0)
    empirical = draws.var(0,unbiased=True)
    expected = smoother.constant_variance(shape,.7)[0]
    assert mean.square().mean().sqrt() < .015
    assert abs(empirical.mean()/expected.mean()-1) < .05
    # Explicitly verify boundaries as well as the interior.
    assert abs(empirical[:,0].mean()/expected[:,0].mean()-1) < .1
    a,b = draws[:,:,:,:,:-1].flatten(), draws[:,:,:,:,1:].flatten()
    corr = torch.corrcoef(torch.stack([a,b]))[0,1]
    assert .4 < corr < .9
    assert expected[0,0,0,0] < expected[0,4,5,5]


def test_smoothing_linear_and_independent_components():
    smoother = GaussianSmoother(1)
    x,y = torch.randn(2,3,8,8,8),torch.randn(2,3,8,8,8)
    torch.testing.assert_close(smoother(2*x-y),2*smoother(x)-smoother(y),atol=1e-6,rtol=1e-5)
    x[:,1:] = 0
    assert torch.count_nonzero(smoother(x)[:,1:]) == 0


def test_variance_with_spatially_varying_scales():
    smoother = GaussianSmoother(.8)
    # Different components and a spatial ramp exercise the variance matching
    # used to compare a learned field with a constant-scale baseline fairly.
    scale = torch.linspace(.2,.9,11).reshape(1,1,1,1,11).expand(1,3,9,10,11)
    scale = scale * torch.tensor([.5,1.,1.5]).reshape(1,3,1,1,1)
    noise = torch.randn(512,3,9,10,11,generator=torch.Generator().manual_seed(97))
    empirical = smoother(scale*noise).var(dim=0,unbiased=True)
    expected = smoother.variance_from_scale(scale)[0]
    for component in range(3):
        assert abs(empirical[component].mean()/expected[component].mean()-1) < .05
