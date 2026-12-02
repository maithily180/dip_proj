"""Experiment 8 - mild linear pre-filters on the real-plate development sets.

On the synthetic test sweep (experiment 3) a mild Gaussian high-pass and a
difference of Gaussians in front of the full-band estimator were the only
pre-processing operators that helped (+2.5 points of estimation success).
They were not part of the real-plate development comparison (experiment 0),
so they were reported but not adopted.  This script closes that gap: it runs
both filters in front of the baseline and of the text-aware (multi-band)
estimator on the *same* LPBlur and CCPD-Blur development subsets and with the
same protocol as experiment 0 (OCR character accuracy after 30 plain RL
iterations with each variant's estimate).

``gray`` and ``multiband`` are the two systems already evaluated in
experiment 0; they are rerun here as controls, and the script checks that
they reproduce the committed development numbers.  For the multi-band
variants the split-half agreement is recorded too, so the frozen gate
(``DEFAULT_GATE``, calibrated for the plain multi-band estimator) can be
applied as it would be in the full pipeline.

Only development images are touched; no held-out number depends on this.

The run is resumable: finished images are appended to ``scratch/08_partial.jsonl``
(not tracked), and a batch that fails for lack of memory is retried after a
pause, so the script can share a busy machine.  Delete that file to start over.

Outputs: results/csv/08_prefilter_dev_real.csv
"""
from __future__ import annotations

import json
import time
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
import pandas as pd

from common import CSV, ROOT, WORKERS, pmap
from real_data import ccpd_items, load_item, lpblur_items
from textdeblur.deconv import richardson_lucy
from textdeblur.estimate import BASELINE, TEXT_AWARE, estimate_blur
from textdeblur.gate import DEFAULT_GATE, consistency, decide
from textdeblur.metrics import char_accuracy

VARIANTS = {
    "gray": BASELINE,                                           # control (experiment 0)
    "highpass": BASELINE.with_(preprocess="highpass"),
    "dog": BASELINE.with_(preprocess="dog"),
    "multiband": TEXT_AWARE,                                    # control (experiment 0)
    "multiband+highpass": TEXT_AWARE.with_(preprocess="highpass"),
    "multiband+dog": TEXT_AWARE.with_(preprocess="dog"),
}
GATED = tuple(v for v in VARIANTS if v.startswith("multiband"))
N_REAL = 150


def real_row(item):
    it = load_item(item)
    b = it.blurred
    before = char_accuracy(it.reader(b), it.truth)
    rows = []
    for name, cfg in VARIANTS.items():
        est = estimate_blur(b, cfg)
        after = char_accuracy(it.reader(np.clip(richardson_lucy(b, est.psf(), num_iter=30), 0, 1)), it.truth)
        row = dict(dataset=item.dataset, image=item.name, truth=it.truth, variant=name,
                   angle=est.angle, length=est.length, cutoff=est.cutoff, confidence=est.confidence,
                   angular_z=est.angular_z, before=before, after=after)
        if name in GATED:
            agree = consistency(b, est, cfg)
            row.update(agreement=agree, accept=decide(est, DEFAULT_GATE, agree).accept)
        rows.append(row)
    return rows


def run_resumable(items, batch: int = 0, retries: int = 60, pause: float = 30.0) -> list[dict]:
    """``real_row`` over ``items`` in small batches with a checkpoint after each."""
    part = ROOT / "scratch" / "08_partial.jsonl"
    part.parent.mkdir(exist_ok=True)
    done: dict[tuple[str, str], list[dict]] = {}
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            rows = json.loads(line)
            done[(rows[0]["dataset"], rows[0]["image"])] = rows
    todo = [it for it in items if (it.dataset, it.name) not in done]
    batch = batch or 2 * WORKERS
    print(f"{len(done)} images already done, {len(todo)} to go", flush=True)
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        for attempt in range(retries):
            try:
                out = pmap(real_row, chunk, chunksize=1)
                break
            except (MemoryError, BrokenProcessPool, cv2.error) as exc:
                print(f"batch at {i}: {type(exc).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(pause)
        else:
            raise SystemExit("gave up: not enough memory")
        with open(part, "a", encoding="utf-8") as fh:
            for it, rows in zip(chunk, out):
                fh.write(json.dumps(rows, default=lambda o: o.item()) + "\n")
                done[(it.dataset, it.name)] = rows
    return [r for it in items for r in done[(it.dataset, it.name)]]


def boot_ci(x, n=2000, seed=0):
    """95% bootstrap interval of the mean of ``x`` (paired differences)."""
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    pd.set_option("display.width", 220)
    items = lpblur_items(N_REAL, "dev") + ccpd_items(N_REAL, "dev")
    real = pd.DataFrame(run_resumable(items))
    real = real[(real.dataset != "lpblur") | (real.truth.str.len() == 6)]
    real.to_csv(CSV / "08_prefilter_dev_real.csv", index=False)

    for ds, d in real.groupby("dataset"):
        g = d.groupby("variant", sort=False)
        t = pd.DataFrame({"n": g.size(), "before": g.before.mean(), "after": g.after.mean(),
                          "improved_pct": 100 * g.apply(lambda x: (x.after > x.before).mean()),
                          "worse_pct": 100 * g.apply(lambda x: (x.after < x.before).mean()),
                          "median_length": g.length.median()}).loc[list(VARIANTS)]
        print(f"\n== {ds} dev subset: OCR character accuracy, RL-30 with each variant's estimate ==")
        print(t.round(3).to_string())

        wide = d.pivot(index="image", columns="variant", values="after")
        print(f"\n== {ds}: paired change in accuracy against the unfiltered estimator (95% bootstrap interval) ==")
        for ref, names in (("gray", ("highpass", "dog")), ("multiband", ("multiband+highpass", "multiband+dog"))):
            for name in names:
                diff = (wide[name] - wide[ref]).values
                lo, hi = boot_ci(diff)
                print(f"  {name:19s} - {ref:9s}: {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]")

        print(f"\n== {ds}: with the frozen gate (refused -> input kept) ==")
        for name in GATED:
            s = d[d.variant == name]
            acc = s.accept.astype(bool).values
            gated = np.where(acc, s.after.values, s.before.values)
            print(f"  {name:19s} accuracy {gated.mean():.3f}  accepted {100 * acc.mean():.0f}%  "
                  f"worse {100 * (gated < s.before.values).mean():.1f}%")

    # the controls must reproduce experiment 0 on the same images
    f0 = CSV / "00_design_dev_real.csv"
    if f0.exists():
        old = pd.read_csv(f0)
        print("\n== Controls against experiment 0 (same images, same code path) ==")
        for name in ("gray", "multiband"):
            a = real[real.variant == name].set_index(["dataset", "image"]).after
            b = old[old.variant == name].set_index(["dataset", "image"]).after.reindex(a.index)
            print(f"  {name:9s} n={len(a)}  missing in experiment 0: {int(b.isna().sum())}  "
                  f"max |difference| in accuracy: {float((a - b).abs().max()):.3g}")
    print("\nwrote results/csv/08_prefilter_dev_real.csv")


if __name__ == "__main__":
    main()
