"""Writes the TikZ sources of the image-grid figures: Fig_1 (teaser), Fig_3 (qualitative), Fig_4 (failure cases) and
Fig_A1 (more qualitative results, appendix).

Every box and label is vector; the photos are the native 256 x 256 renders (no resampling), and the crops are the same
files clipped in TikZ, so a crop shows the real pixels. Boxes come from the fixed rule of analysis/nl_dra_showcase.py
(../img/light.csv: window of largest error reduction; ../img/fail.csv: window of largest error increase).
Visual encoding shared by all figures: solid yellow box = region where DRA reduces the error most; dashed red box =
region where DRA increases the error most.

Usage: bash build.sh (from figures/src), which collects the renders into ../img, runs this script and compiles
every figure with xelatex.
"""

import csv
from pathlib import Path

IMG = Path("../img")
PRE = r"""\documentclass[border=1pt]{standalone}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{tikz}
\definecolor{boxY}{RGB}{255,200,0}
\definecolor{boxR}{RGB}{228,26,28}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm]
"""
POST = "\\end{tikzpicture}\n\\end{document}\n"
GOOD = "boxY,line width=0.9pt"
BAD = "boxR,line width=1.0pt,dash pattern=on 2.2pt off 1.4pt"


def rows(name):
    out = {}
    for r in csv.DictReader(open(IMG / name)):
        b = [int(v) for v in r["box1"].split(",")]
        out[r["case"]] = {"dir": r["case"].replace(":", "_"), "box": (b[0], b[1], b[2]),
                          "psnr": (float(r["psnr_mvsplat"]), float(r["psnr_dra"])),
                          "crop": (float(r["box1_mvsplat"]), float(r["box1_dra"]))}
    return out


def full(x, y, w, path, box, style):
    """Image with its lower-left corner at (x, y), width w, and the box in image pixels (x0, y0, size)."""
    s = w / 256
    x0, y0, n = box
    return (f"\\node[anchor=south west,inner sep=0] at ({x:.4f},{y:.4f}) {{\\includegraphics[width={w:.4f}cm]{{{path}}}}};\n"
            f"\\draw[{style}] ({x + x0 * s:.4f},{y + w - y0 * s:.4f}) rectangle ({x + (x0 + n) * s:.4f},{y + w - (y0 + n) * s:.4f});\n")


def crop(x, y, w, path, box, style):
    """The box region of the image shown as a w x w square at (x, y), framed in the box style."""
    x0, y0, n = box
    s = w / n
    return ("\\begin{scope}\n"
            f"\\clip ({x:.4f},{y:.4f}) rectangle ({x + w:.4f},{y + w:.4f});\n"
            f"\\node[anchor=south west,inner sep=0] at ({x - x0 * s:.4f},{y - (256 - y0 - n) * s:.4f}) {{\\includegraphics[width={256 * s:.4f}cm]{{{path}}}}};\n"
            "\\end{scope}\n"
            f"\\draw[{style}] ({x:.4f},{y:.4f}) rectangle ({x + w:.4f},{y + w:.4f});\n")


def case_block(x, y_top, w, gap, r, title, fs, title_fs, style=GOOD, bold=True):
    """MVSplat | Ours | GT on the first row, their crops on the second; returns the TikZ code and the block height."""
    t, d = "", f"{IMG.as_posix()}/{r['dir']}"
    imgs = [f"{d}/mvsplat_plain.png", f"{d}/dra_plain.png", f"{d}/gt_plain.png"]
    heads = ["MVSplat", "Ours", "GT"]
    yy = y_top
    if title:
        t += f"\\node[anchor=north west,inner sep=0,font={title_fs}] at ({x:.4f},{yy:.4f}) {{{title}}};\n"
        yy -= 0.44
    for i, h in enumerate(heads):
        bf = "\\bfseries" if h == "Ours" else ""
        t += f"\\node[anchor=south,inner sep=0,font={fs}{bf}] at ({x + i * (w + gap) + w / 2:.4f},{yy - 0.3:.4f}) {{{h}}};\n"
    yy -= 0.38
    y_full = yy - w
    for i, p in enumerate(imgs):
        t += full(x + i * (w + gap), y_full, w, p, r["box"], style)
    B = (lambda v: f"\\textbf{{{v}}}") if bold else (lambda v: v)
    lab = [f"{r['psnr'][0]:.2f}", B(f"{r['psnr'][1]:.2f}"), "PSNR (dB)"]
    for i, lb in enumerate(lab):
        t += f"\\node[anchor=north,inner sep=0,font={fs}] at ({x + i * (w + gap) + w / 2:.4f},{y_full - 0.07:.4f}) {{{lb}}};\n"
    y_crop = y_full - 0.44 - w
    for i, p in enumerate(imgs):
        t += crop(x + i * (w + gap), y_crop, w, p, r["box"], style)
    lab = [f"{r['crop'][0]:.2f}", B(f"{r['crop'][1]:.2f}"), "box PSNR"]
    for i, lb in enumerate(lab):
        t += f"\\node[anchor=north,inner sep=0,font={fs}] at ({x + i * (w + gap) + w / 2:.4f},{y_crop - 0.07:.4f}) {{{lb}}};\n"
    return t, y_top - (y_crop - 0.44)


def badge(x, y, text, fill, anchor="south east", font="\\footnotesize", opacity=1.0):
    """Rounded label with white text, anchored at (x, y)."""
    return (f"\\node[anchor={anchor},inner xsep=2.4pt,inner ysep=1.3pt,rounded corners=1.6pt,fill={fill},draw=white,line width=0.35pt,draw opacity=0.9,"
            f"fill opacity={opacity},text opacity=1,text=white,font={font}] at ({x:.4f},{y:.4f}) {{{text}}};\n")


def teaser(case, out, tags=("doubled, smeared", "single highlight")):
    """Column-width teaser: header chips, the three renders with PSNR badges, zoom funnels from the box to the crops,
    and short tags on the MVSplat and DRA crops. Same footprint as the plain grid (8.25 x 6.55 cm)."""
    r = rows("light.csv")[case]
    W, gap, head, zgap = 8.25, 0.1, 0.5, 0.54
    w = (W - 2 * gap) / 3
    d = f"{IMG.as_posix()}/{r['dir']}"
    names = ("MVSplat", "Ours", "GT")
    imgs = (f"{d}/mvsplat_plain.png", f"{d}/dra_plain.png", f"{d}/gt_plain.png")
    bx, by, n = r["box"]
    s = w / 256
    y_full = -head - w
    y_crop = y_full - zgap - w
    bold, small = "\\small\\bfseries", "\\scriptsize\\bfseries"
    t = ""
    for i, (h, img) in enumerate(zip(names, imgs)):
        x = i * (w + gap)
        ours = h == "Ours"
        chip_h = head - 0.1
        t += (f"\\fill[{'chipO' if ours else 'chipG'},rounded corners=2pt] ({x:.4f},{-chip_h:.4f}) rectangle ({x + w:.4f},0);\n"
              f"\\node[font={bold},text={'white' if ours else 'black'}] at ({x + w / 2:.4f},{-chip_h / 2:.4f}) {{{h}}};\n")
        x0, x1, yb = x + bx * s, x + (bx + n) * s, y_full + w - (by + n) * s
        t += (f"\\fill[boxY,fill opacity=0.22] ({x0:.4f},{y_full:.4f}) -- ({x1:.4f},{y_full:.4f}) -- "
              f"({x + w:.4f},{y_crop + w:.4f}) -- ({x:.4f},{y_crop + w:.4f}) -- cycle;\n")
        t += full(x, y_full, w, img, r["box"], GOOD)
        t += (f"\\draw[boxY,line width=0.6pt] ({x0:.4f},{yb:.4f}) -- ({x:.4f},{y_crop + w:.4f}) "
              f"({x1:.4f},{yb:.4f}) -- ({x + w:.4f},{y_crop + w:.4f});\n")
        t += crop(x, y_crop, w, img, r["box"], GOOD)
        if h != "GT":
            fill, op, font = ("chipO", 0.95, bold) if ours else ("black", 0.6, "\\small")
            t += badge(x + w - 0.06, y_full + 0.06, f"{r['psnr'][i]:.2f}\\,dB", fill, font=font, opacity=op)
            t += badge(x + w - 0.08, y_crop + 0.08, f"{r['crop'][i]:.2f}\\,dB", fill, font=font, opacity=op)
            if tags:
                t += badge(x + 0.08, y_crop + w - 0.08, tags[i], "chipO" if ours else "boxR", anchor="north west", font=small,
                           opacity=0.95)
    Path(out).write_text(PRE.replace("\\begin{document}", "\\definecolor{chipO}{RGB}{226,128,38}\n"
                                     "\\definecolor{chipG}{RGB}{228,228,228}\n\\begin{document}") + t + POST, encoding="utf-8")


def grid(name, cases, out, style=GOOD, bold=True):
    rs = rows(name)
    per_row = 3
    W, cgap, gap = 17.4, 0.3, 0.06
    w = (W - (per_row - 1) * cgap - per_row * 2 * gap) / (3 * per_row)
    bw = 3 * w + 2 * gap
    t, y = "", 0.0
    for k in range(0, len(cases), per_row):
        hmax = 0
        for j, (c, title) in enumerate(cases[k:k + per_row]):
            code, h = case_block(j * (bw + cgap), y, w, gap, rs[c], title, "\\footnotesize", "\\small", style, bold)
            t += code
            hmax = max(hmax, h)
        y -= hmax + 0.15
    Path(out).write_text(PRE + t + POST, encoding="utf-8")


if __name__ == "__main__":
    teaser("11357e0934f26aed:94", "Fig_1.tex")
    for c in ("088b93f15ca8745d:80", "000c3ab189999a83:29"):  # alternative teasers
        teaser(c, f"Fig_1_alt_{c[:8]}.tex", tags=None)
    grid("light.csv", [("56f35362431e18dd:126", "(a) Glossy counter top"),
                       ("088b93f15ca8745d:80", "(b) Stainless range hood"),
                       ("90a62bad0442448d:33", "(c) Backlit glass door")], "Fig_3.tex")
    grid("fail.csv", [("6771a51bf0cfce7f:189", "(a) View-dependent reflection"),
                      ("58c83d9168e3dfaf:74", "(b) Flare in one context view"),
                      ("aed2be03745359e1:21", "(c) Door in one context view")], "Fig_4.tex", style=BAD, bold=False)
    grid("light.csv", [("53b1b930bfa3659f:84", "(a) Chandelier"),
                       ("d02c38b38d929091:21", "(b) Pendant lamps and a window"),
                       ("ab4b0f227cf2346f:7", "(c) Mirror facing a window"),
                       ("000c3ab189999a83:29", "(d) Reflections on a wood floor"),
                       ("39e5f256790c3343:19", "(e) Skylight reflected on floor tiles"),
                       ("d408756bb48232eb:153", "(f) Glossy table before a bright window")], "Fig_A1.tex")
    print("written")
