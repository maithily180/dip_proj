"""Prepare the images used by build_deck.js (crops of existing figures and real plates).

    python docs/presentation/make_assets.py      (from Code/)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from textdeblur.data import DATA, imread, imwrite  # noqa: E402
from textdeblur.pipeline import BASELINE_PIPELINE, TEXT_AWARE_PIPELINE, deblur  # noqa: E402

FIG = ROOT / "results" / "figures"
OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)


def crop_frac(src: Path, dst: str, box: tuple[float, float, float, float]):
    """Crop by fractions (left, top, right, bottom) of the image."""
    im = Image.open(src).convert("RGB")
    w, h = im.size
    l, t, r, b = box
    im.crop((int(l * w), int(t * h), int(r * w), int(b * h))).save(OUT / dst)


def title_photo():
    """A real CCPD-Blur street photo, cropped to 16:9 around the plate."""
    name = "0326-11_28-181&510_408&630-408&630_206&590_181&510_383&550-0_0_27_21_26_29_30-30-2.jpg"
    im = Image.open(DATA / "ccpd" / "ccpd_blur" / name).convert("RGB")
    w, h = im.size
    ch = int(w * 9 / 16)
    cy = 570
    top = int(np.clip(cy - ch * 0.55, 0, h - ch))
    im.crop((0, top, w, top + ch)).resize((1920, 1080), Image.LANCZOS).save(OUT / "title_plate.jpg", quality=92)


def split_pair():
    """One held-out LPBlur plate: blurred input and our gated restoration."""
    lp = DATA / "lpblur" / "LPBlur"
    b = imread(lp / "blur" / "grab1281.jpg")
    res = deblur(b, TEXT_AWARE_PIPELINE)
    base = deblur(b, BASELINE_PIPELINE)
    for arr, name in ((b, "split_blurred.png"), (res.restored, "split_restored.png"), (base.restored, "split_baseline.png")):
        tmp = OUT / name
        imwrite(tmp, np.clip(arr, 0, 1))
        Image.open(tmp).resize((1050, 450), Image.LANCZOS).save(tmp)
    print("split plate: accepted", res.accepted, res.reason, "L", round(res.estimate.length, 1), "angle", res.estimate.angle)


def figures():
    crop_frac(FIG / "fig_blur_model.png", "blur_model.png", (0.0, 0.05, 1.0, 1.0))       # drop suptitle
    crop_frac(FIG / "fig_band_limit.png", "band_limit.png", (0.0, 0.06, 1.0, 1.0))        # drop panel titles row
    crop_frac(FIG / "05_gate_real.png", "gate_real_lpblur.png", (0.0, 0.07, 0.5, 1.0))    # LPBlur panel only
    crop_frac(FIG / "06_kohler_kernels.png", "kohler_kernels.png", (0.0, 0.12, 1.0, 1.0))
    crop_frac(FIG / "07_worked_example.png", "worked_example.png", (0.0, 0.0, 1.0, 1.0))
    crop_frac(FIG / "02_heatmap_length_noise.png", "heatmap.png", (0.0, 0.075, 1.0, 1.0))
    crop_frac(FIG / "07_gallery_lpblur.png", "gallery_lpblur.png", (0.0, 0.0, 1.0, 1.0))
    for i, n in enumerate(["grab1282.jpg", "grab1327.jpg", "grab1281.jpg"]):   # hook strip
        Image.open(DATA / "lpblur" / "LPBlur" / "blur" / n).convert("RGB").save(OUT / f"hook_{i}.png")


if __name__ == "__main__":
    title_photo()
    split_pair()
    figures()
    print(sorted(p.name for p in OUT.iterdir()))
