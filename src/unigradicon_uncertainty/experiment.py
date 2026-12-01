"""Reproducible streamed constant-scale experiment and small training entrypoint."""
import argparse
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from icon_registration import LNCC

from .core import GaussianSmoother, OnlineMoments, map_metrics, sample_map, warp
from .data import load_pair, synchronize
from .diagnostics import image_panel, std_panel, grid_panel


ROOT = Path(__file__).resolve().parents[2]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance(args):
    commits = {}
    for name in ["ICON", "uniGradICON"]:
        result = subprocess.run(["git","-C", str(ROOT/"vendor"/name), "rev-parse","HEAD"], capture_output=True, text=True)
        commits[name] = result.stdout.strip() if result.returncode == 0 else "not a local checkout"
    versions = {name: importlib.metadata.version(name) for name in ["torch","numpy","matplotlib","itk","icon-registration","unigradicon"]}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "device": args.device, "versions": versions, "source_commits": commits,
            "cuda_available": torch.cuda.is_available(), "mps_available": torch.backends.mps.is_available(),
            "gpu_name": (torch.cuda.get_device_name(args.device) if args.device.startswith("cuda")
                         else "Apple GPU via MPS" if args.device == "mps" else None)}


def measure_image(warped, fixed, similarity):
    return {"mse": (warped-fixed).square().mean().item(), "lncc_mismatch": similarity(warped,fixed).item()}


def sample_experiment(args, pair, out, scale_map=None):
    """One cached base map; no model forward occurs in this loop."""
    smoother = GaussianSmoother(args.sigma).to(args.device)
    similarity = LNCC(sigma=args.lncc_sigma)
    synchronize(args.device)
    start = time.perf_counter()
    base = warp(pair.moving, pair.phi0)
    synchronize(args.device)
    base_warp_seconds = time.perf_counter()-start
    baseline = {**measure_image(base,pair.fixed,similarity), **map_metrics(pair.phi0)}
    unregistered = measure_image(pair.moving,pair.fixed,similarity)
    np.savez_compressed(out/"base.npz", moving=pair.moving.cpu().numpy(), fixed=pair.fixed.cpu().numpy(),
                        phi0=pair.phi0.cpu().numpy(), warped=base.cpu().numpy())
    rows, summary = [], []
    scales = args.scales if scale_map is None else [None]
    for scale in scales:
        label = f"s{scale:g}" if scale is not None else "learned"
        directory = out/label
        directory.mkdir(exist_ok=True)
        # Reset for a common random-number comparison across scales.
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        moments = OnlineMoments()
        views = []
        first_phi = None
        scale_tensor = pair.phi0.new_tensor(scale) if scale is not None else scale_map
        scale_rows = []
        for i in range(args.samples):
            synchronize(args.device)
            start = time.perf_counter()
            phi, delta = sample_map(pair.phi0, scale_tensor, smoother, generator)
            sampled = warp(pair.moving,phi)
            synchronize(args.device)
            seconds = time.perf_counter()-start
            # Metrics/I/O deliberately excluded from incremental sample+warp time.
            row = {"scale_label": label, "sample": i, "sample_warp_seconds": seconds,
                   **measure_image(sampled,pair.fixed,similarity), **map_metrics(phi),
                   "delta_rms_vox": delta.square().mean().sqrt().item(),
                   "delta_mean_vox": delta.mean().item(),
                   "delta_d_rms_vox": delta[:,0].square().mean().sqrt().item(),
                   "delta_h_rms_vox": delta[:,1].square().mean().sqrt().item(),
                   "delta_w_rms_vox": delta[:,2].square().mean().sqrt().item()}
            rows.append(row)
            scale_rows.append(row)
            moments.update(delta)
            if i < min(3,args.save_samples):
                views.append(sampled.cpu())
            if i == 0:
                first_phi = phi.cpu()
            if i < args.save_samples:
                np.savez_compressed(directory/f"sample_{i:03d}.npz", warped=sampled.cpu().numpy(),
                                    delta_vox=delta.cpu().numpy())
            del phi, delta, sampled
        std = moments.std
        np.savez_compressed(directory/"moments.npz", mean_delta_vox=moments.mean.numpy(), std_delta_vox=std.numpy())
        stats = {"scale_label":label, "pre_smoothing_scale_mean_vox": scale_tensor.mean().item(),
                 "empirical_pointwise_sd_rms_vox": std.square().mean().sqrt().item(),
                 "empirical_mean_field_rms_vox": moments.mean.square().mean().sqrt().item(),
                 "sample_count": args.samples}
        for key in ["mse","lncc_mismatch","folding_fraction","oob_fraction","delta_rms_vox","sample_warp_seconds"]:
            stats[f"{key}_mean"] = float(np.mean([r[key] for r in scale_rows]))
            stats[f"{key}_min"] = min(r[key] for r in scale_rows)
            stats[f"{key}_max"] = max(r[key] for r in scale_rows)
        if scale is not None:
            expected = smoother.constant_variance(pair.phi0.shape[2:], scale, args.device)
            stats["theoretical_pointwise_sd_rms_vox"] = expected.mean().sqrt().item()
        summary.append(stats)
        image_panel(directory/"images.png",pair.moving,pair.fixed,base,views,
                    f"{pair.metadata['source']} | {label} pre-smoothing vox | sigma={args.sigma} vox")
        std_panel(directory/"displacement_std.png", std, f"{args.samples} draws | {label} | post-smoothing spread")
        grid_panel(directory/"sampling_grid.png",pair.phi0,first_phi)
        print(json.dumps(stats),flush=True)
    write_csv(out/"samples.csv",rows)
    write_csv(out/"summary.csv",summary)
    result = {"baseline": baseline, "unregistered": unregistered,
              "base_warp_seconds": base_warp_seconds, "scales": summary,
              "registration_seconds": pair.metadata["registration_seconds"],
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None,
              "gpu_memory_note": "CUDA peak allocated only. CPU runs allocate no GPU memory; MPS exposes current allocation but no peak API."}
    write_json(out/"metrics.json",result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["sample","train"])
    p.add_argument("--config",help="JSON defaults; explicit command-line options override")
    p.add_argument("--source",choices=["synthetic","pretrained"],default="synthetic")
    p.add_argument("--base-cache",help="Sample an existing run's base.npz without repeating registration")
    p.add_argument("--moving")
    p.add_argument("--fixed")
    p.add_argument("--moving-modality",choices=["mri","ct"],default="mri")
    p.add_argument("--fixed-modality",choices=["mri","ct"],default="mri")
    p.add_argument("--model",choices=["unigradicon","multigradicon"],default="unigradicon")
    p.add_argument("--checkpoint",help="Local official regis_net state dict; omitted downloads official model")
    p.add_argument("--shape",type=int,nargs=3,default=[32,32,32],
                   help="Synthetic grid size; pretrained requires 175^3; a cache supplies its own grid")
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--scales",type=float,nargs="+",default=[0,.25,1.0])
    p.add_argument("--sigma",type=float,default=1.0,help="Gaussian width in network-grid voxels")
    p.add_argument("--lncc-sigma",type=int,default=5)
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--save-samples",type=int,default=3)
    p.add_argument("--out",default="results/constant")
    return p


def main():
    p = parser()
    from .head import add_training_arguments
    add_training_arguments(p)
    preliminary,_ = p.parse_known_args()
    if preliminary.config:
        config = json.loads(Path(preliminary.config).read_text())
        unknown = set(config) - {a.dest for a in p._actions}
        if unknown:
            p.error(f"Unknown configuration keys: {sorted(unknown)}")
        p.set_defaults(**config)
    args = p.parse_args()
    if args.samples < 2 or args.save_samples < 0 or args.threads < 1 or min(args.shape) < 2:
        p.error("Need samples>=2, save-samples>=0, threads>=1, spatial sizes>=2")
    if any(not math.isfinite(s) or s < 0 for s in args.scales):
        p.error("Scales must be finite and nonnegative")
    if args.lncc_sigma < 1:
        p.error("lncc-sigma must be a positive integer")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        p.error(f"Output directory is nonempty: {out}; select a fresh --out")
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"config.json",vars(args))
    write_json(out/"provenance.json",provenance(args))
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    pair = load_pair(args)
    write_json(out/"pair.json",pair.metadata)
    if args.mode == "sample":
        with torch.no_grad():
            sample_experiment(args,pair,out)
    else:
        from .head import train_experiment
        train_experiment(args,pair,out)


if __name__ == "__main__":
    main()
