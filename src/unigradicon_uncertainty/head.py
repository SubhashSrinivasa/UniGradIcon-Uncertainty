"""Three-convolution scale head and one-pair mechanics smoke test.

This is a proposed residual objective, not the VoxelMorph generative model.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from icon_registration import LNCC

from .core import GaussianSmoother, identity_map, map_metrics, sample_map, warp
from .data import parameter_digest
from .diagnostics import training_panel


class ScaleHead(nn.Module):
    def __init__(self, hidden=8, initial_scale=.25, floor=1e-4):
        super().__init__()
        if hidden < 1 or not math.isfinite(initial_scale) or not 0 < floor < initial_scale:
            raise ValueError("Need hidden>=1 and 0<floor<initial_scale (finite)")
        self.floor = floor
        self.net = nn.Sequential(
            nn.Conv3d(5,hidden,3,padding=1), nn.ReLU(),
            nn.Conv3d(hidden,hidden,3,padding=1), nn.ReLU(),
            nn.Conv3d(hidden,3,3,padding=1))
        # Tiny nonzero final weights allow gradients in earlier layers at step 1.
        nn.init.normal_(self.net[-1].weight, std=1e-4)
        value = initial_scale-floor
        nn.init.constant_(self.net[-1].bias, value + math.log(-math.expm1(-value)))

    def forward(self, features):
        return F.softplus(self.net(features)) + self.floor


def head_features(pair):
    """F, M(phi0) in [0,1]; u0 in normalized ICON coordinates, channels D,H,W.

    All share the fixed prediction grid. u0 is deliberately kept normalized as
    an input feature; the head OUTPUT is in grid voxels before smoothing.
    """
    with torch.no_grad():
        ident = identity_map(pair.phi0.shape[2:], pair.phi0.device, pair.phi0.dtype)
        return torch.cat([pair.fixed,warp(pair.moving,pair.phi0),pair.phi0-ident],dim=1).detach()


def gaussian_kl(scale, tau):
    """KL of independent PRE-smoothing variables, in grid voxel units.

    Sum includes batch, 3 components, and all spatial voxels. Optimization uses
    sum/numel to keep beta independent of grid size; both are reported.
    """
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    ratio = scale/tau
    terms = .5*(ratio.square()-1-2*torch.log(ratio))
    return terms.sum(),terms.mean()


def train_step(head, optimizer, pair, features, smoother, similarity, generator,
               tau=.5, beta=.01, noise_samples=1):
    if noise_samples < 1 or not math.isfinite(beta) or beta < 0:
        raise ValueError("Need noise_samples>=1 and finite beta>=0")
    if pair.model is not None and any(p.requires_grad for p in pair.model.parameters()):
        raise ValueError("The base model must be frozen before training")
    if pair.phi0.requires_grad or features.requires_grad:
        raise ValueError("Base map and features must be detached")
    optimizer.zero_grad(set_to_none=True)
    logged = {"image_mismatch":0., "kl_sum":0., "kl_mean":0., "loss":0.,
              "sampled_folding_fraction":0., "sampled_oob_fraction":0.}
    # Recompute the small head each draw, then backward immediately. This keeps
    # warp graphs from accumulating when noise_samples>1.
    for _ in range(noise_samples):
        scale = head(features)
        phi,delta = sample_map(pair.phi0,scale,smoother,generator)
        image_loss = similarity(warp(pair.moving,phi),pair.fixed)
        kl_sum,kl_mean = gaussian_kl(scale,tau)
        loss = image_loss + beta*kl_mean
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        (loss/noise_samples).backward()
        with torch.no_grad():
            metrics = map_metrics(phi)
            for key,val in [("image_mismatch",image_loss), ("kl_sum",kl_sum),
                            ("kl_mean",kl_mean), ("loss",loss)]:
                logged[key] += val.item()/noise_samples
            logged["sampled_folding_fraction"] += metrics["folding_fraction"]/noise_samples
            logged["sampled_oob_fraction"] += metrics["oob_fraction"]/noise_samples
    gradients = [p.grad for p in head.parameters()]
    finite = all(g is not None and torch.isfinite(g).all().item() for g in gradients)
    norm = sum(g.square().sum().item() for g in gradients if g is not None)**.5
    frozen_clean = pair.model is None or all(p.grad is None for p in pair.model.parameters())
    if not finite or norm == 0 or not frozen_clean:
        raise RuntimeError("Gradient health check failed")
    logged.update({"gradient_norm":norm, "gradients_finite":finite,
                   "frozen_gradients_absent":frozen_clean,
                   "scale_min":scale.detach().min().item(),
                   "scale_mean":scale.detach().mean().item(),
                   "scale_max":scale.detach().max().item(),
                   "scale_d_mean":scale[:,0].detach().mean().item(),
                   "scale_h_mean":scale[:,1].detach().mean().item(),
                   "scale_w_mean":scale[:,2].detach().mean().item()})
    optimizer.step()
    return logged


def add_training_arguments(p):
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--hidden",type=int,default=8)
    p.add_argument("--initial-scale",type=float,default=.25)
    p.add_argument("--scale-floor",type=float,default=1e-4)
    p.add_argument("--tau",type=float,default=.5,help="Fixed prior pre-smoothing scale in grid voxels")
    p.add_argument("--beta",type=float,default=.01,help="Weight on KL_mean, not KL_sum")
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--noise-samples",type=int,default=1)


def train_experiment(args,pair,out):
    from .experiment import sample_experiment, write_csv, write_json
    if args.steps < 1 or args.noise_samples < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Need positive steps, noise_samples, and learning rate")
    head = ScaleHead(args.hidden,args.initial_scale,args.scale_floor).to(args.device)
    optimizer = torch.optim.Adam(head.parameters(),lr=args.lr)
    features = head_features(pair)
    smoother = GaussianSmoother(args.sigma).to(args.device)
    similarity = LNCC(sigma=args.lncc_sigma)
    generator = torch.Generator(device=args.device).manual_seed(args.seed+1)
    before = parameter_digest(pair.model)
    initial_head = parameter_digest(head)
    rows = []
    for step in range(args.steps):
        row = {"step": step+1, **train_step(head,optimizer,pair,features,smoother,similarity,generator,
                     args.tau,args.beta,args.noise_samples)}
        rows.append(row)
        print(row,flush=True)
    after = parameter_digest(pair.model)
    if before != after:
        raise RuntimeError("Frozen model parameters changed")
    if initial_head == parameter_digest(head):
        raise RuntimeError("Head weights did not change")
    with torch.no_grad():
        scale = head(features).detach()
        learned_variance = smoother.variance_from_scale(scale).mean().item()
        unit_variance = smoother.constant_variance(scale.shape[2:],1.,args.device).mean().item()
    write_json(out/"spread_match.json",{
        "matched_constant_pre_smoothing_scale_vox":math.sqrt(learned_variance/unit_variance),
        "learned_theoretical_pointwise_sd_rms_vox":math.sqrt(learned_variance),
        "criterion":"Equal spatial/component mean post-smoothing variance, with same grid, smoother and boundary"})
    np.savez_compressed(out/"predicted_scale.npz",scale_pre_smoothing_vox=scale.cpu().numpy())
    torch.save({"state_dict":head.cpu().state_dict(),"hidden":args.hidden,
                "floor":args.scale_floor,"initial_scale":args.initial_scale,
                "input_normalization":"F, M(phi0) in [0,1]; u0 in ICON normalized D,H,W coordinates",
                "output_units":"network-grid voxels, pre-smoothing",
                "config":vars(args)},out/"head.pt")
    write_csv(out/"training.csv",rows)
    write_json(out/"training_checks.json", {"frozen_sha256_before":before,"frozen_sha256_after":after,
               "frozen_weights_unchanged":before==after,"base_model_present":pair.model is not None,
               "head_weights_changed":initial_head!=parameter_digest(head),
               "all_gradients_finite_nonzero":all(r["gradients_finite"] and r["gradient_norm"]>0 for r in rows),
               "scope":"One-pair mechanics smoke test; no validation or calibration evaluation"})
    training_panel(out/"training.png",rows)
    with torch.no_grad():
        sample_experiment(args,pair,out,scale_map=scale)
