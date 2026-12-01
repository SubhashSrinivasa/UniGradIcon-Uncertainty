"""Frozen base maps and official preprocessing, isolated from sampling."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .core import identity_map, warp


@dataclass
class Pair:
    moving: torch.Tensor
    fixed: torch.Tensor
    phi0: torch.Tensor
    model: torch.nn.Module | None
    metadata: dict


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    elif str(device) == "mps":
        torch.mps.synchronize()


def parameter_digest(model):
    """CPU hash avoids keeping a second copy of the pretrained weights."""
    digest = hashlib.sha256()
    if model is not None:
        for name, p in model.named_parameters():
            digest.update(name.encode())
            digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def synthetic_pair(shape, device="cpu"):
    ident = identity_map(shape, device)
    def blobs(coords):
        image = torch.zeros_like(coords[:, :1])
        for center, width, amplitude in [((.42,.50,.48),.15,1.), ((.66,.37,.61),.09,.7), ((.3,.68,.65),.07,.5)]:
            c = coords.new_tensor(center).view(1,3,1,1,1)
            image += amplitude * torch.exp(-((coords-c).square().sum(1, keepdim=True)) / (2*width**2))
        return image
    moving = blobs(ident)
    phi0 = ident.clone()
    # Known fixed->moving sampling translation: 1.25, -0.75, 0.5 grid voxels.
    shift = ident.new_tensor([1.25,-.75,.5]).view(1,3,1,1,1)
    factors = ident.new_tensor([n-1 for n in shape]).view(1,3,1,1,1)
    phi0 += shift / factors
    fixed = warp(moving, phi0)
    return Pair(moving, fixed, phi0, None,
                {"source": "synthetic_known_translation", "registration_seconds": 0.0,
                 "registration_note": "Analytic map; no pretrained inference", "shape": list(shape),
                 "known_translation_vox": [1.25,-.75,.5]})


def load_pair(args):
    if args.base_cache:
        if args.mode != "sample":
            raise ValueError("--base-cache is for sampling; train loads the model to verify frozen parameters")
        path = Path(args.base_cache)
        with np.load(path,allow_pickle=False) as z:
            moving,fixed,phi0 = [torch.from_numpy(z[key]).to(args.device) for key in ["moving","fixed","phi0"]]
        if (moving.ndim != 5 or moving.shape[:2] != (1,1) or fixed.shape != moving.shape
                or phi0.shape != (1,3,*moving.shape[2:]) or min(moving.shape[2:])<2):
            raise ValueError("Invalid cached single-pair image/map shapes")
        if not all(torch.isfinite(t).all() for t in [moving,fixed,phi0]):
            raise ValueError("Cached arrays must be finite")
        metadata_path = path.parent/"pair.json"
        original = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        return Pair(moving,fixed,phi0,None,
                    {**original,"source":"cached_"+original.get("source","base"),
                     "base_cache":str(path.resolve()),"shape":list(moving.shape[2:]),
                     "original_registration_seconds":original.get("registration_seconds"),
                     "registration_seconds":0.,"registration_note":"Cached final map; no new inference"})
    if args.source == "synthetic":
        return synthetic_pair(args.shape, args.device)
    if not args.moving or not args.fixed:
        raise ValueError("Pretrained inference requires --moving and --fixed")
    if tuple(args.shape) != (175,175,175):
        raise ValueError("Released pretrained inference requires --shape 175 175 175")
    import itk
    import unigradicon
    from icon_registration import config
    # Official constructors read this global device setting.
    config.device = torch.device(args.device)
    paths = [args.moving, args.fixed]
    modalities = [args.moving_modality, args.fixed_modality]
    tensors, geometry = [], []
    start = time.perf_counter()
    print("Preprocessing moving and fixed images with official uniGradICON preprocessing",flush=True)
    for path, modality in zip(paths, modalities):
        img = itk.imread(str(path))
        geometry.append({"path": str(Path(path).resolve()), "sha256": file_digest(path), "spacing": list(img.GetSpacing()),
                         "origin": list(img.GetOrigin()), "direction": np.asarray(img.GetDirection()).tolist(),
                         "shape": list(np.asarray(img).shape), "modality": modality})
        preprocessed = unigradicon.preprocess(img, modality=modality)
        t = torch.from_numpy(np.array(preprocessed, dtype=np.float32))[None,None].to(args.device)
        tensors.append(F.interpolate(t, (175,175,175), mode="trilinear", align_corners=False))
    synchronize(args.device)
    preprocessing_seconds = time.perf_counter() - start
    start = time.perf_counter()
    print(f"Loading frozen {args.model} on {args.device}",flush=True)
    model = unigradicon.get_model_from_model_zoo(args.model, weights_location=args.checkpoint)
    model.eval().requires_grad_(False)
    synchronize(args.device)
    load_seconds = time.perf_counter() - start
    moving, fixed = tensors
    synchronize(args.device)
    start = time.perf_counter()
    print("Running one deterministic registration cascade at 175^3",flush=True)
    with torch.no_grad():
        # Same forward cascade as model.forward, but only M->F: no reverse pass
        # or deterministic training losses. Evaluate its FINAL composed function.
        model.identity_map.isIdentity = True
        transform = model.regis_net(moving, fixed)
        phi0 = transform(model.identity_map).detach()
    synchronize(args.device)
    registration_seconds = time.perf_counter() - start
    print(f"Registration completed in {registration_seconds:.3f} seconds",flush=True)
    checkpoint = args.checkpoint or f"network_weights/{args.model}1.0/Step_2_final.trch"
    return Pair(moving.detach(), fixed.detach(), phi0, model,
                {"source": "pretrained", "model": args.model, "checkpoint": args.checkpoint,
                 "checkpoint_sha256": file_digest(checkpoint),
                 "geometry": geometry, "shape": [175]*3, "preprocessing_seconds": preprocessing_seconds,
                 "model_load_seconds": load_seconds, "registration_seconds": registration_seconds,
                 "registration_note": "One forward cascade and final-map evaluation, excluding preprocessing/load/base warp"})
