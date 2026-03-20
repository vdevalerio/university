"""
Circuit diagram utilities — compile circuitikz to PNG via pdflatex.

Usage in org-babel:

    from utils.circuit import compile_circuit

    compile_circuit(r'''
    \\draw (0,0) to[R=$R$] (3,0);
    ''', savefig="img/01-signals/resistor.png")
    print("img/01-signals/resistor.png")

The circuitikz body goes inside ``compile_circuit``; no \\documentclass or
\\begin{document} needed.  Options (e.g. ``american``) go in ``tikz_options``.
"""

import pathlib
import subprocess
import tempfile

_PREAMBLE = r"""\documentclass[tikz, border=4pt]{{standalone}}
\usepackage[{options}]{{circuitikz}}
"""

_BODY = r"""\begin{{document}}
\begin{{circuitikz}}
{body}
\end{{circuitikz}}
\end{{document}}
"""


def compile_circuit(body, savefig, options="siunitx, american", dpi=200):
    """
    Compile a circuitikz body to a PNG and save it to *savefig*.

    Parameters
    ----------
    body        : str  — content of the circuitikz environment (no wrapper needed)
    savefig     : str  — output path, e.g. ``"img/circuit.png"``
    options     : str  — circuitikz package options (default: ``"siunitx, american"``)
    dpi         : int  — resolution for the PNG (default: 200)
    """
    out = pathlib.Path(savefig)
    out.parent.mkdir(parents=True, exist_ok=True)

    source = _PREAMBLE.format(options=options) + _BODY.format(body=body)

    with tempfile.TemporaryDirectory() as tmp:
        tex = pathlib.Path(tmp) / "circuit.tex"
        tex.write_text(source)

        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", tmp, str(tex)],
            capture_output=True, text=True
        )
        pdf = pathlib.Path(tmp) / "circuit.pdf"
        if not pdf.exists():
            raise RuntimeError(
                "pdflatex failed:\n" + result.stdout[-2000:]
            )

        subprocess.run(
            ["magick", "-density", str(dpi), str(pdf), "-quality", "95", str(out)],
            check=True
        )
