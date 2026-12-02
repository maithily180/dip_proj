"""Write script_build/presentation_script.tex: each slide image with its spoken script.

    powershell -File render.ps1 -deck <abs path to pptx> -outdir <abs path to script_build>
    python make_script_pdf.py
    cd script_build && pdflatex presentation_script.tex
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "script_build"
script = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
WPM = 150


def tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("ö", r"\"o")):
        s = s.replace(a, b)
    return s


secs = [round(len(t.split()) / WPM * 60) for _, t in script]
total = sum(secs)
parts = []
for who in ("Inesh", "Maithily", "Shravan"):
    idx = [i + 1 for i, (w, _) in enumerate(script) if w == who]
    t = sum(secs[i - 1] for i in idx)
    parts.append(f"{who} & slides {idx[0]} to {idx[-1]} & about {t // 60} min {t % 60:02d} s \\\\")

blocks = []
for i, ((who, text), s) in enumerate(zip(script, secs), 1):
    prev = script[i - 2][0] if i > 1 else None
    hand = f"\\handoff{{{who} takes over from {prev}}}\n" if prev and prev != who else ""
    blocks.append(
        "\\begin{minipage}{\\textwidth}\n" + hand +
        f"\\slidehead{{{i:02d}}}{{{who}}}{{about {s} seconds}}\n\n\\vspace{{5pt}}\n"
        f"\\includegraphics[width=0.6\\textwidth]{{slide{i:02d}.png}}\n\n\\vspace{{7pt}}\n"
        f"{{\\fontsize{{13.5}}{{19.5}}\\selectfont {tex(text)}\\par}}\n"
        "\\end{minipage}\n\\vspace{20pt}\n\n")

doc = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.9in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{fancyhdr}
\definecolor{acc}{HTML}{E9B90F}
\definecolor{sec}{HTML}{5C5A55}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\color{sec} Seeing Through the Shake: presentation script}
\fancyhead[R]{\small\color{sec}\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\parindent}{0pt}
\newcommand{\slidehead}[3]{{\large\bfseries Slide #1\hfill #2}\\{\small\color{sec} #3}}
\newcommand{\handoff}[1]{\colorbox{acc}{\small\bfseries\strut\ #1\ }\\[6pt]}
\begin{document}
{\LARGE\bfseries Seeing Through the Shake}\\[4pt]
{\large Presentation script, one block per slide}\\[14pt]
Read each block out loud while its slide is on screen. Timings assume about """ + str(WPM) + r""" words a
minute, so the whole talk runs about """ + f"{total // 60} min {total % 60:02d} s" + r""". The same text is in the
speaker notes of the PowerPoint file.\\[10pt]
\begin{tabular}{lll}
\toprule
Presenter & Slides & Speaking time \\
\midrule
""" + "\n".join(parts) + r"""
\bottomrule
\end{tabular}
\vspace{18pt}

""" + "".join(blocks) + r"""
\end{document}
"""
(OUT / "presentation_script.tex").write_text(doc, encoding="utf-8")
print("wrote presentation_script.tex, total", total, "s")
