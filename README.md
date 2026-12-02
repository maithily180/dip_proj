# Seeing Through the Shake

**Text-aware PSF estimation for blind motion deblurring of license plates and low-texture text.**
Digital Image Processing course project: Inesh Roy (2024112015), Maithily Gauravkumar Bhala
(2024117011), Shravan Kannan (2024117003).

A classical, training-free pipeline: the blur angle and length are read off the image's own
spectrum (Radon transform and cepstrum), a confidence gate decides whether the estimate can be
trusted, and Richardson-Lucy deconvolution restores the image, or the input is returned unchanged
with an explicit reason.

## Repository layout

| Folder | Contents |
|---|---|
| [`Project_Report/`](Project_Report/) | the final project report [`project_report.pdf`](Project_Report/project_report.pdf) (23 pages), the presentation [`seeing_through_the_shake.pptx`](Project_Report/seeing_through_the_shake.pptx) and its read-aloud script [`presentation_script.pdf`](Project_Report/presentation_script.pdf) |
| [`Code/`](Code/) | the complete codebase: the `textdeblur` library, experiment scripts, a notebook demo on real data, results (tables, figures, logs), the Streamlit demo, tests and documentation. Start with [`Code/README.md`](Code/README.md). |
| [`Model_Chat_History/`](Model_Chat_History/) | model chat history used for the project (empty for now) |

## Quick start

```bash
cd Code
python -m venv .venv
. .venv/Scripts/activate            # Windows (Git Bash); source .venv/bin/activate on Linux/macOS
pip install -e ".[ocr,demo,dev]"
pytest                              # 67 tests
jupyter notebook notebooks/project_demo.ipynb   # walkthrough on real data
streamlit run demo/app.py           # interactive demo
python experiments/run_all.py       # regenerate every number and figure (needs the datasets)
```

## Results at a glance (held-out test data)

| Real motion-blurred plates (LPBlur, 397) | OCR character accuracy | plates made worse |
|---|---|---|
| blurred input | 0.176 | – |
| classical baseline | 0.241 | 19.1% |
| text-aware estimator | 0.497 | 9.8% |
| text-aware estimator + gate | 0.407 | 0.8% |

On CCPD-Blur, whose blur is mostly not linear motion, the gate refuses 82% of the images and
recovers most of the damage that unconditional deblurring causes (0.68 against 0.19), without
beating the untouched input (0.76). Details, the synthetic sweeps and the Köhler benchmark are in
the project report.
