"""Build (and optionally execute) notebooks/project_demo.ipynb.

    python notebooks/build_notebook.py            # write the notebook
    jupyter nbconvert --to notebook --execute --inplace notebooks/project_demo.ipynb
"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Seeing Through the Shake: project demo on real data

This notebook shows the project deliverables end to end:

1. **Real blurred license plates** (CCPD-Blur crops shipped in `demo/samples/`): blind PSF
   estimation, the confidence gate, and Richardson-Lucy restoration.
2. **A known blur**: a sharp plate blurred with a known kernel, so the estimate can be checked.
3. **The frequency-domain evidence** behind every estimate.
4. **Real motion-blurred plates from LPBlur** with paired sharp images and OCR before/after
   (runs when the dataset is under `data/`, see the README).
5. **The quantitative results** of the full evaluation (held-out test data), read from `results/`.

Run it from the `Code/` folder after `pip install -e ".[ocr,demo,dev]"`."""),
    code("""import sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "textdeblur").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from textdeblur.data import imread, DATA
from textdeblur.pipeline import deblur, TEXT_AWARE_PIPELINE, BASELINE_PIPELINE
from textdeblur.estimate import TEXT_AWARE, BASELINE, estimate_blur
from textdeblur.gate import DEFAULT_GATE, consistency
from textdeblur.blur import convolve, add_noise
from textdeblur.psf import motion_psf
from textdeblur.metrics import psnr, laplacian_variance

print("text-aware estimator:", TEXT_AWARE)
print("gate:", DEFAULT_GATE)
pd.set_option("display.width", 160)"""),
    md("""## 1. Real blurred plates (CCPD-Blur)

Each image goes through the full pipeline: multi-band Radon-cepstrum estimate, gate (dip depth
and split-half agreement), and Richardson-Lucy (30 iterations) if the gate accepts. A refused
image is returned unchanged, with the reason."""),
    code("""samples = sorted((ROOT / "demo" / "samples").glob("ccpd_blur_real_*.png"))
fig, axes = plt.subplots(len(samples), 3, figsize=(12, 3.2 * len(samples)))
for row, path in zip(axes, samples):
    img = imread(path)
    res = deblur(img, TEXT_AWARE_PIPELINE)
    est = res.estimate
    row[0].imshow(img); row[0].set_title(f"input: {path.name}", fontsize=9)
    row[1].imshow(res.psf, cmap="magma")
    row[1].set_title(f"PSF L={est.length:.1f}px, {est.angle:.1f} deg\\nconfidence {est.confidence:.1f} sigma", fontsize=9)
    row[2].imshow(np.clip(res.restored, 0, 1))
    row[2].set_title(("RESTORED" if res.accepted else "REFUSED (input kept)") + "\\n" + res.reason, fontsize=8)
    for a in row: a.axis("off")
plt.tight_layout(); plt.show()"""),
    md("""## 2. A known blur: is the estimate right?

A sharp CCPD plate is blurred with a known line kernel and noise; the estimate is compared with
the truth and the restoration with the sharp image."""),
    code("""sharp = imread(ROOT / "demo" / "samples" / "sharp_plate_1.png")
true_L, true_angle, sigma = 15, 30.0, 0.01
blurred = add_noise(convolve(sharp, motion_psf(true_L, true_angle)), sigma, np.random.default_rng(0))
res = deblur(blurred, TEXT_AWARE_PIPELINE)
est = res.estimate
print(f"true PSF:      L = {true_L} px, angle = {true_angle} deg")
print(f"estimated PSF: L = {est.length:.2f} px, angle = {est.angle:.2f} deg")
print(f"gate: {'accept' if res.accepted else 'refuse'} - {res.reason}")
print(f"PSNR blurred {psnr(blurred, sharp, 8):.2f} dB -> restored {psnr(res.restored, sharp, 8):.2f} dB")
fig, ax = plt.subplots(1, 3, figsize=(14, 3))
for a, im, t in zip(ax, [sharp, blurred, res.restored], ["sharp", "blurred (known kernel)", "restored (blind)"]):
    a.imshow(np.clip(im, 0, 1)); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()"""),
    md("""## 3. The frequency-domain evidence

The blur leaves dark null stripes in the log-spectrum. The 1-D FFT of every Radon projection of
the log-spectrum gives a (direction x lag) cepstrum map; its deepest negative dip is the
(angle, length) of the blur."""),
    code("""lo = int(np.ceil(est.config.min_length))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
S = est.spectrum
ax[0].imshow(S, cmap="gray", vmin=np.percentile(S, 2), vmax=np.percentile(S, 99.5))
ax[0].set_title(f"log-spectrum (band limit {est.cutoff:g} Nyquist)"); ax[0].axis("off")
v = np.percentile(np.abs(est.profiles[:, lo + 2:]), 99.5)
ax[1].imshow(est.profiles[:, lo:].T, aspect="auto", origin="lower", cmap="RdBu", vmin=-v, vmax=v,
             extent=[0, 180, lo, est.profiles.shape[1]])
ax[1].plot(est.angle, est.length, "o", mfc="none", mec="k", ms=14, mew=2)
ax[1].set_xlabel("direction (deg)"); ax[1].set_ylabel("lag (px)"); ax[1].set_title("Radon-cepstrum map")
p = est.profile
ax[2].plot(p); ax[2].axvline(est.length, color="r", ls="--", label="estimate"); ax[2].axvline(true_L, color="k", ls=":", label="truth")
ax[2].set_xlim(lo, len(p) - 1); ax[2].set_xlabel("lag (px)"); ax[2].set_title("profile along the detected direction"); ax[2].legend()
plt.tight_layout(); plt.show()"""),
    md("""## 4. Real motion-blurred plates (LPBlur) with OCR

LPBlur pairs each real blurred plate with a sharp exposure. The plates below are from the
held-out test set; the OCR reading of the sharp image is the reference. This section needs
`data/lpblur/LPBlur/` and the `ocr` extra; it is skipped otherwise."""),
    code("""lp = DATA / "lpblur" / "LPBlur"
if not lp.exists():
    print("LPBlur not found under", lp, "- skipping (see README, 'Data').")
else:
    from textdeblur.ocr import PlateReader
    from textdeblur.metrics import char_accuracy
    reader = PlateReader()
    test = pd.read_csv(ROOT / "results" / "csv" / "05_real_lpblur.csv", keep_default_na=False)
    picks = list(test.sort_values("acc_text_aware_gated", ascending=False).name[:3]) + \\
            list(test[~test.text_aware_accept].name[:1])
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 2.3 * len(picks)))
    for row, name in zip(axes, picks):
        b = imread(lp / "blur" / name); s = imread(lp / "sharp" / name)
        truth = reader.read_plate(s)
        base = deblur(b, BASELINE_PIPELINE)
        ours = deblur(b, TEXT_AWARE_PIPELINE)
        for a, im, t in zip(row, [b, base.restored, ours.restored, s],
                            ["blurred", "classical baseline", "text-aware + gate", "sharp reference"]):
            txt = reader.read_plate(im)
            a.imshow(np.clip(im, 0, 1)); a.axis("off")
            label = f"{t}\\nOCR '{txt}' ({100 * char_accuracy(txt, truth):.0f}%)"
            if t == "text-aware + gate" and not ours.accepted:
                label = "text-aware: REFUSED\\n" + label.split(chr(10))[1]
            a.set_title(label, fontsize=8.5)
    plt.tight_layout(); plt.show()"""),
    md("""## 5. Quantitative results (held-out test data)

All numbers come from `experiments/run_all.py`; design choices were made on separate
development splits. The tables below are read from `results/csv/`."""),
    code("""real = pd.read_csv(ROOT / "results" / "csv" / "05_summary.csv")
cols = ["dataset", "system", "n", "char_acc", "ci_lo", "ci_hi", "exact", "improved", "worse", "psnr", "ssim", "accepted"]
print("O5 - OCR character accuracy on real plates")
display(real[cols].round(3))"""),
    code("""sweep = pd.read_csv(ROOT / "results" / "csv" / "02_summary.csv")
print("O2 - PSF estimation success (%) by image class and angle strategy")
display(sweep.pivot_table(index="variant", columns="cls", values="success_pct").round(1))"""),
    code("""pre = pd.read_csv(ROOT / "results" / "csv" / "03_summary.csv")
print("O3 - estimation success (%) per pre-processing variant")
display(pre.pivot_table(index="variant", columns="cls", values="success_pct").round(1)
        .assign(mean=lambda t: t.mean(axis=1)).sort_values("mean", ascending=False).round(1))"""),
    code("""gate = pd.read_csv(ROOT / "results" / "csv" / "04_gate_test_synthetic.csv")
print("O4 - the frozen gate on held-out synthetic trials")
display(gate[gate.gate != "strict"][["cls", "variant", "gate", "accept", "harm_avoided", "good_withheld", "harmed", "mean_gain"]].round(3))"""),
    code("""from IPython.display import Image, display
for f in ["05_real_ocr.png", "02_success_by_class.png", "07_gallery_lpblur.png"]:
    display(Image(filename=str(ROOT / "results" / "figures" / f), width=900))"""),
    md("""## Reproducing everything

```bash
pip install -e ".[ocr,demo,dev]"
pytest                          # 67 tests
python experiments/run_all.py   # every number and figure (about 3 hours, needs the datasets)
streamlit run demo/app.py       # interactive demo
```"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parent / "project_demo.ipynb"
nbf.write(nb, out)
print("wrote", out)
