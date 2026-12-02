"""Explanatory figures for the project report (not experiment results).

    python Project_Report/make_figures.py   (from the repository root)

Writes Project_Report/figures/fig_blur_model.png and fig_band_limit.png.
Needs the CCPD subset and LPBlur under Code/data/ (see README, "Data").
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from common import make_trial, sources  # noqa: E402
from textdeblur.blur import add_noise, convolve  # noqa: E402
from textdeblur.data import DATA, imread, to_gray  # noqa: E402
from textdeblur.estimate import TEXT_AWARE, estimate_blur  # noqa: E402
from textdeblur.psf import motion_psf  # noqa: E402
from textdeblur.spectrum import log_spectrum  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.dpi": 170, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def radial_profile(spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = spec.shape[0]
    yy, xx = np.indices(spec.shape)
    r = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    nb = n // 2
    r = np.minimum(r, nb)
    s = np.bincount(r.ravel(), spec.ravel(), minlength=nb + 1)[:nb]
    c = np.bincount(r.ravel(), minlength=nb + 1)[:nb]
    prof = ndimage.uniform_filter1d(s / np.maximum(c, 1), 5)
    return np.arange(nb) / nb, prof


def fig_blur_model():
    """PSF, transfer function and blurred-image spectrum for three motions."""
    src = next(s for s in sources() if s.cls == "plate" and s.split == "test")
    cases = [(9, 0.0), (17, 30.0), (25, 120.0)]
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.2))
    for row, (L, a) in enumerate(cases):
        sharp, blurred = make_trial(src, L, a, 0.005)
        k = motion_psf(L, a, size=41)
        K = np.log(1e-3 + np.abs(np.fft.fftshift(np.fft.fft2(k, (256, 256)))))
        S = log_spectrum(blurred, size=256, window="tukey")
        panels = [(sharp if row == 0 else None, "sharp plate crop" if row == 0 else ""),
                  (k, f"PSF: L = {L} px, {a:.0f} deg"),
                  (K, "log |K|: sinc nulls, spacing 1/L"),
                  (S, "log-spectrum of the blurred crop")]
        for col, (img, title) in enumerate(panels):
            ax = axes[row, col]
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.imshow(blurred, cmap="gray", vmin=0, vmax=1)
                ax.set_title("blurred crop" if row else "blurred crop (input)", fontsize=8.5)
                ax.set_ylabel(f"L={L}, {a:.0f} deg", fontsize=9)
                continue
            if col == 3:
                lo, hi = np.percentile(img, [2, 99.7])
                ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
            else:
                ax.imshow(img, cmap="magma" if col == 1 else "gray")
            ax.set_title(title, fontsize=8.5)
    fig.suptitle("Linear motion blur in the frequency domain: the null stripes encode angle and length",
                 fontsize=10.5, y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / "fig_blur_model.png")
    plt.close(fig)


def fig_band_limit():
    """Why the text-aware stage limits the band on real plates."""
    syn_src = next(s for s in sources() if s.cls == "plate" and s.split == "test")
    _, syn = make_trial(syn_src, 19, 20.0, 0.01)
    real = imread(DATA / "lpblur" / "LPBlur" / "blur" / "grab10128.jpg")
    items = [("synthetic plate, L=19, noise 0.01", syn), ("real LPBlur plate", to_gray(real))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    colors = ["#2a6fb0", "#c0392b"]
    for i, (name, img) in enumerate(items):
        S = log_spectrum(img, size=512, window="tukey")
        lo, hi = np.percentile(S, [2, 99.7])
        axes[i].imshow(S, cmap="gray", vmin=lo, vmax=hi)
        axes[i].set_title(f"log-spectrum: {name}", fontsize=8.5)
        axes[i].set_xticks([]); axes[i].set_yticks([])
        r, p = radial_profile(S)
        axes[2].plot(r, p - p[-20:].mean(), color=colors[i], lw=1.6, label=name)
    est = estimate_blur(real, TEXT_AWARE)
    for c in (0.3, 0.5, 1.0):
        axes[2].axvline(c, color="k", lw=0.7, ls=":")
        axes[2].text(c, axes[2].get_ylim()[1] if False else 0.2, f" {c:g}", fontsize=8, va="bottom")
    axes[2].axhline(0, color="#999999", lw=0.7)
    axes[2].set_xlabel("radius (fraction of Nyquist)")
    axes[2].set_ylabel("mean log-magnitude above the floor")
    axes[2].set_title(f"radial profile (dotted: the three band limits; the real plate's "
                      f"estimate uses {est.cutoff:g})", fontsize=8.5)
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_band_limit.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_blur_model()
    fig_band_limit()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
