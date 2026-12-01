"""Coordinates use ICON's [0,1] convention and tensor spatial-axis order.

Images: [B,1,D,H,W]. Maps/displacements: [B,3,D,H,W], channels D,H,W.
All public scale and smoothing-width arguments are network-grid voxel units.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from icon_registration.mermaidlite import compute_warped_image_multiNC


def identity_map(shape, device="cpu", dtype=torch.float32):
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError("Need three spatial sizes >= 2")
    axes = [torch.linspace(0, 1, n, device=device, dtype=dtype) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]


def voxel_factors(field):
    """Multiply normalized displacements by these to get grid voxels."""
    return field.new_tensor([n - 1 for n in field.shape[2:]]).view(1, 3, 1, 1, 1)


def warp(moving, phi):
    """Pull moving intensities onto the fixed grid with an absolute map.

    ICON handles conversion to grid_sample, including reversing D,H,W to W,H,D.
    Trilinear interpolation, align_corners=True, border intensity extrapolation.
    The map itself is never clamped.
    """
    spacing = [1.0 / (n - 1) for n in moving.shape[2:]]
    return compute_warped_image_multiNC(moving, phi, spacing, 1, zero_boundary=False)


class GaussianSmoother(nn.Module):
    """Fixed separable channel-independent convolution, zero padding.

    sigma is in grid voxels; radius=ceil(3*sigma). Zero padding reduces variance
    near faces/edges/corners. It remains a linear operator, including there.
    """
    def __init__(self, sigma):
        super().__init__()
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        self.sigma = sigma
        self.radius = math.ceil(3 * sigma)
        x = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2) if sigma else torch.ones(1)
        self.register_buffer("kernel", kernel / kernel.sum())

    def forward(self, a):
        channels = a.shape[1]
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = len(self.kernel)
            k = self.kernel.to(a).reshape(1, 1, *shape).expand(channels, 1, *shape)
            a = F.conv3d(a, k, padding=tuple(self.radius if i == axis else 0 for i in range(3)), groups=channels)
        return a

    def constant_variance(self, shape, scale=1.0, device="cpu"):
        """Exact pointwise variance C diag(scale²) C^T for constant scale.

        Convolve ones with squared kernels (do not renormalize squared kernels).
        This also accounts for the zero-padding boundary.
        """
        return self.variance_from_scale(torch.full((1,3,*shape),float(scale),device=device))

    def variance_from_scale(self, scale):
        """Exact marginal variance for any fixed scale map, without dense covariance."""
        v = scale.square()
        for axis in range(3):
            dims = [1, 1, 1]
            dims[axis] = len(self.kernel)
            k2 = self.kernel.to(v).square().reshape(1, 1, *dims).expand(v.shape[1], 1, *dims)
            v = F.conv3d(v, k2, padding=tuple(self.radius if i == axis else 0 for i in range(3)), groups=v.shape[1])
        return v


def sample_map(phi0, scale, smoother, generator):
    """Reparameterized draw. No rejection, clamping, or per-draw rescaling."""
    eps = torch.randn(phi0.shape, dtype=phi0.dtype, device=phi0.device, generator=generator)
    delta_vox = smoother(scale * eps)
    return phi0 + delta_vox / voxel_factors(phi0), delta_vox


def jacobian_determinant(phi):
    """det(d phi_i / d x_j), with all x and phi coordinates normalized.

    First-order forward differences at common lower cell corners. No identity
    is added: phi is already an absolute map. Includes (N_j-1) derivative scale.
    This is a discrete diagnostic, not proof of continuous invertibility.
    """
    origin = phi[:, :, :-1, :-1, :-1]
    derivatives = [
        (phi[:, :, 1:, :-1, :-1] - origin) * (phi.shape[2] - 1),
        (phi[:, :, :-1, 1:, :-1] - origin) * (phi.shape[3] - 1),
        (phi[:, :, :-1, :-1, 1:] - origin) * (phi.shape[4] - 1),
    ]
    # Scalar expansion avoids a large per-voxel 3x3 matrix allocation.
    a, b, c = derivatives
    return (a[:, 0] * (b[:, 1]*c[:, 2] - b[:, 2]*c[:, 1])
            - b[:, 0] * (a[:, 1]*c[:, 2] - a[:, 2]*c[:, 1])
            + c[:, 0] * (a[:, 1]*b[:, 2] - a[:, 2]*b[:, 1]))


def map_metrics(phi):
    det = jacobian_determinant(phi)
    return {"folding_fraction": (det <= 0).float().mean().item(),
            "jacobian_min": det.min().item(),
            "oob_fraction": ((phi < 0) | (phi > 1)).any(dim=1).float().mean().item()}


class OnlineMoments:
    """Welford moments on CPU: memory independent of number of draws."""
    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def update(self, x):
        x = x.detach().cpu()
        self.count += 1
        if self.mean is None:
            self.mean = x.clone()
            self.m2 = torch.zeros_like(x)
        else:
            delta = x - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (x - self.mean)

    @property
    def std(self):
        return (self.m2 / max(self.count - 1, 1)).clamp_min(0).sqrt()
