"""Render the completion report from saved measurements; run after experiments."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT/relative).read_text())


def rows(relative):
    with (ROOT/relative).open() as f:
        return list(csv.DictReader(f))


def main():
    brain = read("results/brain_constant_mps/metrics.json")
    trained = read("results/brain_train/metrics.json")
    matched = read("results/brain_matched_constant/metrics.json")
    synth = read("results/synthetic_constant/metrics.json")
    synth_train = read("results/synthetic_train/metrics.json")
    synth_match = read("results/synthetic_matched_constant/metrics.json")
    stress = read("results/synthetic_stress/metrics.json")
    checks = read("results/brain_train/training_checks.json")
    match = read("results/brain_train/spread_match.json")
    training = rows("results/brain_train/training.csv")
    provenance = read("results/brain_train/provenance.json")
    verify = (ROOT/"results/verification.txt").read_text().strip().splitlines()[-1]
    out = ["# First uncertainty extension: completed experiment report", "",
           "Completed 27 November 2026 on the local Apple M2 (8 GiB unified RAM), using CPU for tiny synthetic experiments and the MPS GPU backend for actual pretrained inference and training. No CUDA GPU was present.", "",
           "## What was implemented", "",
           "An isolated runnable project with frozen official uniGradICON inference, additive zero-mean Gaussian displacement noise, fixed channelwise Gaussian smoothing, a permanent constant-scale sweep, streamed sample moments, image/grid/SD figures, Jacobian/OOB diagnostics, and a three-convolution positive scale head. The head uses the proposed image-mismatch plus pre-smoothing Gaussian-KL objective. No cascade changes, velocity integration, Bayesian weights, dropout, or learned deformation basis were introduced.", "",
           "The workspace was initially empty; there was no applicable AGENTS.md, local dataset, or checkpoint. Official sources were cloned without modification. Public assets were then downloaded from the official release and ICON test-data service; their fingerprints are saved in `data/manifest.json` and the real-run provenance. Setup and exact commands are in [README.md](README.md).", "",
           "## Completed runs", "",
           "| Run | Data/grid | Backend | Draws and steps | Output |",
           "|---|---|---|---|---|",
           "| Constant baseline | Analytic translated 3D blobs, 32³ | CPU | 32 draws each at s0=0,0.25,1; sigma=1 | [synthetic_constant](results/synthetic_constant/metrics.json) |",
           "| Head smoke | Same synthetic pair | CPU | 8 steps, then 32 draws | [synthetic_train](results/synthetic_train/training.csv) |",
           "| Matched constant | Same synthetic pair/map | CPU | 32 draws, s0=0.2740713 | [comparison](results/synthetic_matched_constant/metrics.json) |",
           "| Constant baseline | ICON public MRI subjects 2→8, official 175³ | MPS | 8 draws each at s0=0,0.25,1; sigma=1 | [brain_constant_mps](results/brain_constant_mps/metrics.json) |",
           "| Frozen pretrained head smoke | Same public MRI pair, 175³ | MPS | 3 steps (hidden=4), then 8 draws | [brain_train](results/brain_train/training.csv) |",
           "| Matched constant | Cached exact head-run mean map | MPS | 8 draws, variance-matched s0 | [comparison](results/brain_matched_constant/metrics.json) |",
           "| Folding stress | Analytic translated blobs, 24³ | CPU | 16 draws each at s0=0,1,3; sigma=0.5 | [synthetic_stress](results/synthetic_stress/metrics.json) |", "",
           "The MRI pair is the two images named `2_T1w_acpc_dc_restore_brain.nii.gz` and `8_T1w_acpc_dc_restore_brain.nii.gz` used by the official uniGradICON/ICON tests. These are one-pair mechanics experiments; no validation split or generalization measurement was performed. Future datasets must be split by subject.", "",
           "## Actual pretrained constant-scale results", "",
           "All scale/spread values below are network-grid voxels. Spread is spatial/component RMS of empirical pointwise SD across draws; it is not the configured pre-smoothing s0.", "",
           "| Pre-smoothing s0 | Measured final spread | Theoretical final spread | Mean MSE | Mean LNCC mismatch | Mean folding % | Mean OOB % | Sample+warp seconds |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in brain["scales"]:
        out.append(f"| {s['pre_smoothing_scale_mean_vox']:.2f} | {s['empirical_pointwise_sd_rms_vox']:.6f} | {s['theoretical_pointwise_sd_rms_vox']:.6f} | {s['mse_mean']:.8f} | {s['lncc_mismatch_mean']:.6f} | {100*s['folding_fraction_mean']:.6f} | {100*s['oob_fraction_mean']:.4f} | {s['sample_warp_seconds_mean']:.3f} |")
    b = brain["baseline"]
    out += ["",f"Unregistered MSE was {brain['unregistered']['mse']:.8f}; deterministic MSE was {b['mse']:.8f}. The base map already had {100*b['folding_fraction']:.6f}% nonpositive discrete Jacobians (minimum determinant {b['jacobian_min']:.6f}). At s0=1, the per-draw folding range was {100*brain['scales'][-1]['folding_fraction_min']:.6f}–{100*brain['scales'][-1]['folding_fraction_max']:.6f}%. These samples increased mismatch and folding slightly; they do not improve the frozen mean.", "",
            f"One deterministic forward cascade and final-map evaluation took {brain['registration_seconds']:.3f} s. The separate base warp took {brain['base_warp_seconds']:.3f} s. Sampling timers exclude metrics, CPU transfers for moments, plotting and file writes. GPU peak allocation is unavailable from this PyTorch MPS API (it exposes current allocations, not peak). CUDA peak reporting is implemented but could not be exercised here. These laptop timings are descriptive smoke measurements.", "",
            "The initial full-resolution CPU attempt was stopped after a process sample showed a 12 GiB physical footprint in `slow_conv3d`, exceeding 8 GiB physical RAM. Its incomplete output is explicitly marked in [attempt.json](results/brain_constant/attempt.json). The separate MPS run completed successfully; model resolution was not reduced.", "",
            "## Head training and spread-matched comparison", "",
            "The real head had 5 input channels and hidden width 4, with output initialized near 0.25 voxels; tau=0.5 voxels, beta=0.01 on KL_mean, sigma=1 voxel, Adam lr=0.001, and one noise draw per step. Both KL reductions are logged. The population contains 3×175³=16,078,125 scale elements.", "",
            "| Step | Image LNCC mismatch | KL sum | KL mean | Scale mean (pre-update) | Gradient norm |",
            "|---:|---:|---:|---:|---:|---:|"]
    for r in training:
        out.append(f"| {r['step']} | {float(r['image_mismatch']):.8f} | {float(r['kl_sum']):.1f} | {float(r['kl_mean']):.6f} | {float(r['scale_mean']):.6f} | {float(r['gradient_norm']):.6f} |")
    learned,constant = trained["scales"][0],matched["scales"][0]
    out += ["",f"All head gradient checks passed, and the pretrained parameter SHA256 was exactly unchanged: `{checks['frozen_sha256_after']}`. The head weights changed. The post-update mean scale was {learned['pre_smoothing_scale_mean_vox']:.6f} voxels. Since tau is larger than the initialization, movement toward larger scales is consistent with the KL term; three steps do not establish useful spatial uncertainty.", "",
            f"The theoretical variance-matched constant scale is **{match['matched_constant_pre_smoothing_scale_vox']:.8f} voxels**. The same cached final map and seed were used for its comparison:", "",
            "| Model | Measured final spread (voxels) | Mean MSE | Mean LNCC mismatch | Mean folding % |",
            "|---|---:|---:|---:|---:|"]
    for label,s in [("Learned head",learned),("Spread-matched constant",constant)]:
        out.append(f"| {label} | {s['empirical_pointwise_sd_rms_vox']:.8f} | {s['mse_mean']:.9f} | {s['lncc_mismatch_mean']:.8f} | {100*s['folding_fraction_mean']:.6f} |")
    sl,sc = synth_train["scales"][0],synth_match["scales"][0]
    out += ["",f"For the synthetic head, the matched comparison was likewise unpersuasive: learned vs constant final spread {sl['empirical_pointwise_sd_rms_vox']:.8f} vs {sc['empirical_pointwise_sd_rms_vox']:.8f} voxels, with mean MSE {sl['mse_mean']:.9f} vs {sc['mse_mean']:.9f}. No improvement claim is justified by this smoke test.", "",
            "## Coordinate, distribution and gradient verification", "",
            f"The focused suite result is **{verify}**; the skipped backend was CUDA. See [verification.txt](results/verification.txt). Checks cover:", "",
            "- Exact zero perturbation, reproducible seeded draws, one-voxel pulls in D/H/W on noncubic grids, and the expected object-motion direction.",
            "- Identity, translated, non-diagonal affine and reflected-map Jacobians, with normalized coordinate scaling and determinant sign.",
            "- Linear componentwise smoothing, approximately zero empirical mean, expected variance including boundaries, and positive neighbor dependence.",
            "- Nonzero finite head gradients with beta=0, proving the image→warp→noise→head gradient path, and unchanged frozen parameters in a tiny official ICON wrapper.",
            "- The same translation/seed/zero/gradient path on MPS, plus exact saved zero-scale real warp equality in [zero_scale_checks.json](results/brain_constant_mps/zero_scale_checks.json).", "",
            f"With sigma=1 on the 32³ synthetic grid, measured SD at s0=1 was {synth['scales'][-1]['empirical_pointwise_sd_rms_vox']:.6f}, versus theoretical {synth['scales'][-1]['theoretical_pointwise_sd_rms_vox']:.6f} voxels. No folds occurred in the small synthetic initial sweep. In the separate sigma=0.5 stress sweep, mean folding rose to {100*stress['scales'][1]['folding_fraction_mean']:.2f}% at s0=1 and {100*stress['scales'][2]['folding_fraction_mean']:.2f}% at s0=3. No samples were rejected or repaired.", "",
            "## Figures and saved data", "",
            "- [Real fixed/moving/base/sample images](results/brain_constant_mps/s1/images.png)",
            "- [Real sampling-grid projection](results/brain_constant_mps/s1/sampling_grid.png)",
            "- [Empirical displacement SD maps](results/brain_constant_mps/s1/displacement_std.png)",
            "- [Real head training curves](results/brain_train/training.png)",
            "- [Real learned-scale sample views](results/brain_train/learned/images.png)",
            "- [Stress sampling grid](results/synthetic_stress/s3/sampling_grid.png)", "",
            "NPZ files retain a few sampled warps and voxel perturbations, the base arrays, and full empirical mean/SD maps. CSV files retain every draw's mismatch, folding, OOB, spread, and sample+warp latency. Arrays are on the network grid and are not physical-space transformations.", "",
            "## Versions and remaining choices", ""]
    out.append(f"Python {provenance['python']}; "+", ".join(f"{k} {v}" for k,v in provenance['versions'].items())+".")
    out.append("")
    for name,commit in provenance["source_commits"].items():
        out.append(f"- [{name} commit {commit}](https://github.com/uncbiag/{name}/tree/{commit})")
    out += ["", "The coordinate convention, preprocessing, interpolation, zero-padding choice, objective reductions, and unit conversions are documented in README.md. Open modeling choices include prior scale, KL weight, smoothing width/boundaries, the mismatch's treatment of background and OOB, and whether displacement-only variability is useful for the intended anatomy. No dense covariance or physical millimeter conversion is used. Full-resolution CPU execution is limited by this laptop's memory; CUDA execution remains untested.", "",
            "The next justified experiment is a small subject-separated pilot with suitable landmarks or repeated annotation information. Keep the final mean frozen; compare learned and constant scales matched for post-smoothing spread, sweep tau/beta and smoothing width, and measure correspondence error, coverage, folding and OOB together. The smoke results justify that evaluation and the mechanics, not larger training yet.", "",
            "**Neither visual samples, successful gradients, low folding, nor image similarity establish calibration.** Anatomical plausibility and calibration require independent reference-based evaluation."]
    (ROOT/"REPORT.md").write_text("\n".join(out)+"\n")


if __name__ == "__main__":
    main()
