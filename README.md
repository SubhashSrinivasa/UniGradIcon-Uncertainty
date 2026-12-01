# Correlated displacement uncertainty for frozen uniGradICON

This is an experimental baseline around the **final composed sampling map** of
pretrained uniGradICON. It adds spatially correlated variation; neither the
sampler nor a successful training smoke test establishes calibrated or
anatomically correct uncertainty. See [REPORT.md](REPORT.md) for completed runs.

The project is separate from the official repositories in `vendor/`. Their source
is unmodified. Constant-scale sampling remains available independently of the
learned head.

## Setup

From this directory, with [uv](https://docs.astral.sh/uv/) and Git installed:

```bash
bash scripts/setup.sh
.venv/bin/python -m pytest -q
```

The script creates a Python 3.11 virtual environment, fetches the pinned official
source commits, and installs `requirements.lock`. It preserves existing vendor
checkouts and stops if their commits differ. The lock records the environment
actually used on macOS arm64, including PyTorch 2.15.0, ICON 1.1.9, uniGradICON
1.0.6, ITK 5.4.8, and NumPy 2.4.6. On another platform use compatible wheels for
that platform; CUDA requires a suitable PyTorch installation. CPU is the default
for tiny tests; the full pretrained experiment uses the tested MPS backend on
this M2. Full-resolution CPU inference exceeded this machine's 8 GB RAM.

## Run the permanent constant-scale baseline

The fast synthetic run uses three Gaussian blobs and a known translation. It
requires no data or checkpoint downloads:

```bash
.venv/bin/python -m unigradicon_uncertainty.experiment sample \
  --config configs/synthetic_constant.json
```

For actual pretrained registration, download only the two brain images used in
the official ICON test suite and the official uniGradICON checkpoint:

```bash
.venv/bin/python scripts/fetch_demo.py
.venv/bin/python -m unigradicon_uncertainty.experiment sample \
  --config configs/brain_constant.json --device mps --out results/brain_constant_mps
```

For your own single-channel volumes:

```bash
ugi-uncertainty sample --source pretrained --shape 175 175 175 \
  --moving /path/moving.nii.gz --fixed /path/fixed.nii.gz \
  --moving-modality mri --fixed-modality mri --model unigradicon \
  --checkpoint network_weights/unigradicon1.0/Step_2_final.trch \
  --scales 0 0.25 1.0 --sigma 1 --samples 16 --save-samples 3 \
  --seed 2026 --device mps --out results/my_pair
```

Use `ct` for CT inputs. `--model multigradicon` selects the official multimodal
model instead; omit `--checkpoint` to let the official constructor download that
model's default weights. An explicit checkpoint must be the matching official
`regis_net` state dict. The released shape is always **175³**, including when
inputs have another size. No instance optimization is performed.

For a CUDA server, use `--device cuda` and a fresh output directory with either
brain configuration, for example:

```bash
ugi-uncertainty sample --config configs/brain_constant.json \
  --device cuda --out results/brain_cuda
ugi-uncertainty train --config configs/brain_train.json \
  --device cuda --out results/brain_train_cuda
```

The server needs a compatible CUDA-enabled PyTorch installation. These commands
are provided for reproducibility; no CUDA server was used in the completed runs.

Config files are JSON defaults; explicit flags override them. An output directory
must be empty or new to preserve earlier runs. For reruns add, for example,
`--out results/brain_constant_repeat`. `--threads 2` limits CPU thread use.
`ugi-uncertainty --help` lists all parameters.
Sampling seeds are reset for each scale so comparisons use common random noise.
Training noise uses `seed+1`; evaluation uses `seed`. Reproduction is checked
within the same software/backend, not bitwise across CPU, MPS, and CUDA.

Each run writes:

- `config.json`, `provenance.json`, and `pair.json`: exact settings, software and
  source versions, source image geometry, and registration/preprocessing times.
- `metrics.json`, `summary.csv`, and `samples.csv`: baseline and unregistered
  image mismatch, aggregate statistics, and every sampled map's metrics.
- `base.npz`: network-grid moving/fixed images, `phi0`, and deterministic warp.
- Per-scale `images.png`, `sampling_grid.png`, and `displacement_std.png`.
- Per-scale `moments.npz`: empirical mean perturbation and sample SD (denominator
  `N-1`), in voxel units; `sample_*.npz`: a few warps and voxel perturbations.

NPZ arrays use tensor order `[B,C,D,H,W]`. They are **network-grid arrays**, not
physical-space NIfTI transformations. Their values must not be interpreted as
millimeters. Input geometry is recorded but no physical-space output conversion
is implemented here. Large run arrays are local diagnostics and can occupy
hundreds of MB. Only a few samples are saved; all draws enter the CSV and moments.

## Coordinates and the distribution

Let `M` be moving and `F` fixed. The deterministic output is an absolute pull map:

```text
M(phi0(x)) ≈ F(x)                 x is on the fixed prediction grid
u0 = phi0 - identity
a = s * epsilon                  epsilon is independent N(0,1)
delta_vox = GaussianSmooth(a)
phi_sample = phi0 + delta_vox / [D-1, H-1, W-1]
```

`s0` (manual scale), `s` (predicted scale), and `tau` (fixed prior scale) are all
**pre-smoothing standard deviations in network-grid voxels**. The sampler uses
three components in tensor spatial-axis order **D,H,W**. For arrays produced by
ITK this corresponds to array axes z,y,x, with physical orientation carried by
the image metadata. Identity goes from 0 to 1 along each axis. One voxel along
component `j` is `1/(N_j-1)` in the map. A positive pull-map displacement samples
from a larger moving index, so an object moves toward a smaller output index.

This follows the pinned official implementation:

- [uniGradICON network construction](https://github.com/uncbiag/uniGradICON/blob/7678cebe3967ce506bfd2c92489b324c349cb1cc/src/unigradicon/__init__.py)
  wraps displacement networks in `FunctionFromVectorField`, then composes them
  with `TwoStepRegistration`. We call this frozen forward cascade once and
  evaluate its final function on the identity grid. The reverse cascade and
  deterministic training losses are unnecessary for this experiment.
- [ICON's wrappers](https://github.com/uncbiag/ICON/blob/5987ff367d850cca7965c5b52e36524454c070fd/src/icon_registration/network_wrappers.py)
  define `M(phi_AB) ≈ F`, normalized spacing `1/(N-1)`, and the composition order.
- [ICON's actual warp](https://github.com/uncbiag/ICON/blob/5987ff367d850cca7965c5b52e36524454c070fd/src/icon_registration/mermaidlite.py)
  converts [0,1] coordinates into [-1,1], reverses component order for PyTorch,
  and uses trilinear interpolation (`spline_order=1`), `align_corners=True`, and
  border intensity extrapolation. We reuse this function, including gradients.
- Official `unigradicon.preprocess` clamps MRI from its minimum to the 99th
  percentile, or CT to [-1000,1000], then normalizes to [0,1]. We call it directly.
  Resizing follows [ICON's ITK wrapper](https://github.com/uncbiag/ICON/blob/5987ff367d850cca7965c5b52e36524454c070fd/src/icon_registration/itk_wrapper.py):
  trilinear interpolation with `align_corners=False`. Image resizing and subsequent
  coordinate-map warping intentionally have different `align_corners` settings.
  This follows official index-grid preprocessing; it does not physically
  reorient/regrid the two inputs before inference.

The fixed smoother is separable and channel independent. `--sigma` is a Gaussian
standard deviation in **prediction-grid voxels**, with kernel radius
`ceil(3*sigma)`, normalized kernel weights, and **zero padding** on every axis.
`sigma=0` gives the identity filter. Zero padding reduces spread near boundaries.
The image warp uses border extrapolation; this is distinct from noise smoothing.

Because smoothing is linear, `E[delta]=0` and `E[phi_sample]=phi0`. The average
warped image need not equal the deterministic warp, because image interpolation
is nonlinear in the coordinates. The final pointwise SD generally differs from
`s`. For constant `s0`, its exact variance is obtained by convolving `s0²` times
ones with **squared** kernel weights, including the zero-padding boundary.
`summary.csv` compares the spatial RMS of empirical pointwise SD with this exact
prediction. Finite-sample mean maps and SD maps contain Monte Carlo noise.

The implicit covariance is `C diag(s²) Cᵀ`; no dense covariance matrix is built.
Each component is independent of the other components, while locations within
one component are correlated. This does not model arbitrary cross-component
covariance. These are additive displacement perturbations to the composed map,
not velocity fields or composition with another transform. Smooth draws can
still fold. Coordinates are not clamped; samples are not rejected, individually
rescaled, or repaired.

## Train the minimal head

After verifying the constant-scale baseline:

```bash
.venv/bin/python -m unigradicon_uncertainty.experiment train \
  --config configs/synthetic_train.json
# Short real-pair version; same downloaded assets as above:
.venv/bin/python -m unigradicon_uncertainty.experiment train \
  --config configs/brain_train.json
```

The head is three padded 3D convolutions: `5 -> hidden -> hidden -> 3`, with ReLU
between layers and `softplus + 1e-4` at the output. Default `hidden=8`; the real
brain smoke configuration uses 4 to keep memory modest. Inputs are concatenated
`[F, M(phi0), u0]`, all on the fixed prediction grid. The first two channels are
normalized intensities; the last three are displacement in **normalized ICON
map coordinates**, without extra per-pair scaling. Output scales use voxel units.
Tiny nonzero final weights and inverse-softplus bias initialize output near
`--initial-scale 0.25` voxels and permit earlier-layer gradients from the first step.

The pretrained model is in evaluation mode with every parameter frozen. Base
maps and head input features are detached. The path from the head through scales,
noise multiplication, smoothing, coordinate conversion, and warp retains its
gradient. Only the head is passed to Adam. The fixed mean registration never
changes. This is a deliberately small one-pair smoke test, not a training system
or a generalization experiment; there are no train/validation subjects or claims.

The proposed objective is:

```text
q(a|M,F) = Normal(0, diag(s²))      p(a) = Normal(0, tau² I)
KL_sum = 0.5 * sum((s/tau)² - 1 - 2*log(s/tau))
KL_mean = KL_sum / number_of_scale_elements
loss = average_sampled_LNCC_mismatch + beta * KL_mean
```

KL is computed in the **pre-smoothing variables**. `KL_sum` sums over batch,
components, and grid voxels; `KL_mean` divides by their count. Both are logged.
The `beta` parameter weights **KL_mean**, not KL_sum. `tau` is fixed and distinct
from head initialization and the constant baseline's `s0`.

Image mismatch is official `icon_registration.LNCC(sigma=5)`, `1 - mean(local
normalized correlation)`, over all batch/channel/spatial elements, with the
library's Gaussian local averaging and numerical stabilizer. Even identical
images can have a nonzero mismatch due to that stabilizer. MSE in diagnostics is
the mean squared normalized intensity difference. All voxels, including border
extrapolations, contribute. This choice can allow boundary artifacts; OOB is
reported explicitly. `--noise-samples` averages Monte Carlo draws per step
(default 1); each draw's graph is backpropagated and released before the next.

Training adds `training.csv`, `training.png`, `training_checks.json`, `head.pt`,
`predicted_scale.npz`, `spread_match.json`, and the same sampling diagnostics for the final head. Logs
include pre-update image loss, KL sum/mean, scale min/mean/max and component means,
gradient norm/health, sampled folding and OOB. Saved predicted scales and final
sampling are post-update. Before/after SHA256 digests check pretrained parameters
exactly, without keeping another full copy in memory.

The residual-model objective is inspired by
[probabilistic registration](https://arxiv.org/abs/1903.03545), but it does not
reproduce the VoxelMorph generative model. Image loss alone can shrink scales;
KL instead pulls them toward the chosen prior. With the deliberately small
number of steps, learning mostly demonstrates this tradeoff. No independently
sampled forward/reverse consistency loss is used.

## Verification and interpretation

The focused suite uses tiny volumes and checks exact zero scale, seeded draws,
one-voxel translations in all components on a noncubic grid, affine Jacobians and
reflection sign, smoother linearity, boundary-aware variance, approximately
zero mean, neighbor dependence, head gradients with `beta=0`, and unchanged
frozen parameters in a tiny official ICON wrapper. The small wrapper test is
synthetic and distinct from the pretrained smoke run.

Folding fraction is the fraction of common lower cell corners with `det J <= 0`.
Forward differences of the **absolute map** are divided by normalized grid
spacing; identity is not added again. All nine derivative entries are used in
the determinant. OOB fraction counts grid locations with any map component
outside [0,1], before border image extrapolation. Displacement spread is measured
on perturbations in voxel units, both per-draw component RMS and empirical
pointwise SD across draws. Discrete Jacobians cannot prove invertibility between
grid locations.

Registration time is one frozen cascade plus final-map evaluation, excluding
image preprocessing, checkpoint loading, and the base warp. Incremental sampling
time includes noise generation, smoothing, map addition, and image warp, with
device synchronization, excluding metrics, CPU moment transfers, figures, and
disk writes. GPU peak allocated memory is recorded for CUDA; the verified CPU
runs have no GPU allocation to report. Samples stream one at a time and Welford
moments live on CPU. A maximum of three preview warps and one grid map are kept
on CPU for figures.

To compare learned and constant models fairly, rerun the permanent constant
baseline with a scale matching the learned model's **overall post-smoothing
spread**, using the same seed, smoother, pair, and sample count. Comparing just
the mean pre-smoothing scale can be misleading when predicted scales vary.
`spread_match.json` gives the constant pre-smoothing scale with exactly the same
theoretical mean post-smoothing variance, computed with squared smoothing weights.
Use `--base-cache` to hold the very same final map fixed in this comparison:

```bash
ugi-uncertainty sample --base-cache results/brain_train/base.npz \
  --device mps --sigma 1 --samples 8 --seed 2026 \
  --scales VALUE_FROM_SPREAD_MATCH_JSON --out results/brain_matched_constant
```

This flag is only for sampling. Training loads the frozen model so its parameter
digest can be checked. The cache also provides a way to repeat sampling without
loading the pretrained model at all.

Additional subjects must be split by subject before future training/validation.
Calibration needs separate reference information, such as appropriate landmarks
or repeated annotations; an attractive map or good similarity is insufficient.

To inspect the folding failure mode deliberately on tiny synthetic images:

```bash
ugi-uncertainty sample --config configs/synthetic_stress.json
```

This stress configuration uses narrower smoothing and larger noise. It is
separate from the initial small-scale baseline and never repairs folded draws.

## Code map

- `core.py`: coordinates, official warp, linear sampler, Jacobians, online moments.
- `data.py`: analytic synthetic example, official pretrained preprocessing/inference.
- `head.py`: minimal CNN, exact diagonal KL, training/gradient checks.
- `experiment.py`: configuration, streamed experiments, metrics and provenance.
- `diagnostics.py`: exported image, grid, SD, and training figures.
