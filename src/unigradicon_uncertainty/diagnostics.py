"""Small exported figures; all axes are network-grid indices, not millimeters."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def mid_slice(t):
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t
    a = a.reshape(a.shape[-3:])
    return a[a.shape[0] // 2]


def image_panel(out, moving, fixed, base, samples, title):
    panels = [("Moving", moving), ("Fixed", fixed), ("Deterministic warp", base)]
    panels += [(f"Sample {i+1}", s) for i,s in enumerate(samples)]
    fig, axs = plt.subplots(2, 3, figsize=(11,7), constrained_layout=True)
    for ax, (label, im) in zip(axs.flat, panels):
        ax.imshow(mid_slice(im), cmap="gray", origin="lower", vmin=0, vmax=1)
        ax.set_title(label)
        ax.set_xlabel("W index")
        ax.set_ylabel("H index")
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def std_panel(out, std, title):
    fig, axs = plt.subplots(1,3, figsize=(11,3.5), constrained_layout=True)
    vmax = max(float(std.max()), 1e-8)
    for c, ax in enumerate(axs):
        im = ax.imshow(mid_slice(std[0,c]), origin="lower", vmin=0, vmax=vmax, cmap="magma")
        ax.set_title(f"Component {['D','H','W'][c]}")
        ax.set_xlabel("W index")
    fig.colorbar(im, ax=axs, label="Empirical SD (grid voxels)", shrink=.8)
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def grid_panel(out, phi0, phi_sample):
    fig, axs = plt.subplots(1,2, figsize=(10,4.5), constrained_layout=True)
    for ax, phi, label in zip(axs, [phi0,phi_sample], ["Deterministic map", "Sampled map"]):
        p = phi.detach().cpu().numpy()[0]
        p = p[:,p.shape[1]//2]
        h,w = p.shape[1:]
        yy,xx = p[1]*(h-1), p[2]*(w-1)
        step = max(2, min(h,w)//12)
        for i in range(0,h,step):
            ax.plot(xx[i,:], yy[i,:], color="tab:blue", linewidth=.6)
        for j in range(0,w,step):
            ax.plot(xx[:,j], yy[:,j], color="tab:blue", linewidth=.6)
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.set_xlabel("Moving W coordinate (grid voxels)")
        ax.set_ylabel("Moving H coordinate (grid voxels)")
    fig.suptitle("Mid-D sampling grid projection; D displacement is not shown")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_panel(out, rows):
    fig,axs = plt.subplots(1,3, figsize=(12,3.5), constrained_layout=True)
    steps = [r["step"] for r in rows]
    for ax,key,label in zip(axs, ["image_mismatch","kl_mean","scale_mean"],
                           ["Sampled LNCC mismatch","KL / scale element","Pre-smoothing scale (voxels)"]):
        ax.plot(steps, [r[key] for r in rows], marker=".")
        ax.set_xlabel("Step")
        ax.set_title(label)
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    fig.savefig(out, dpi=150)
    plt.close(fig)
