"""Small flowchart helper for the design figures (matplotlib only). Coordinates are in units of 0.1 inch, so a box of w=20 is 2 in wide.
Box kinds (also distinguishable in greyscale by fill and border): data (grey fill), proc (white), model (blue tint, blue border), test (orange tint, dashed border),
note (no fill, dashed grey border). Text always wears the ink colour. check() warns when a text does not fit inside its box."""
from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from . import figstyle as S

KIND = {"data": ("#efefef", S.INK2, "-", 1.0), "proc": ("#ffffff", S.INK, "-", 1.0), "model": ("#dce9fa", S.BLUE, "-", 1.4),
        "test": ("#fde6d9", S.ORANGE, (0, (4, 2)), 1.5), "note": ("#ffffff", "#9a9a9a", (0, (3, 2)), 0.9), "frame": ("#fafafa", "#b5b5b5", "-", 0.9)}


class Flow:
    def __init__(self, w: float = 72, h: float = 40):
        S.apply(); self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 10, h / 10)); self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")
        self.items = []; self.fig.patch.set_facecolor("white")

    def box(self, x, y, w, h, title="", body="", kind="proc", fs=7.4, tfs=8.2, align="center", z=2):
        fc, ec, ls, lw = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, ls=ls, lw=lw, zorder=z); self.ax.add_patch(p)
        ts = []
        top = y + h - 0.9
        if kind == "frame":
            if title: ts.append(self.ax.text(x + 1.0, y + h - 0.7, title, ha="left", va="top", fontsize=tfs, fontweight="bold", color=S.INK, zorder=z + 1))
        else:
            lh = lambda f, n: n * f * 0.1736 * 1.2                      # block height in units (1 unit = 0.1 in = 7.2 pt)
            if title and body:
                nt, nb = title.count("\n") + 1, body.count("\n") + 1; H = lh(tfs, nt) + 0.6 + lh(fs, nb); top = y + h / 2 + H / 2; xx = x + w / 2 if align == "center" else x + 1.0
                ts.append(self.ax.text(xx, top, title, ha=align, va="top", fontsize=tfs, fontweight="bold", color=S.INK, zorder=z + 1, linespacing=1.2))
                ts.append(self.ax.text(xx, top - lh(tfs, nt) - 0.6, body, ha=align, va="top", fontsize=fs, color=S.INK, zorder=z + 1, linespacing=1.2))
            elif title or body:
                ts.append(self.ax.text(x + w / 2 if align == "center" else x + 1.0, y + h / 2, title or body, ha=align, va="center", fontsize=tfs if title else fs, fontweight="bold" if title else "normal", color=S.INK, zorder=z + 1, linespacing=1.2))
        self.items.append((p, ts, title or body)); return dict(x=x, y=y, w=w, h=h, l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))

    def text(self, x, y, s, fs=7.4, ha="left", va="center", bold=False, color=None, z=3):
        t = self.ax.text(x, y, s, ha=ha, va=va, fontsize=fs, fontweight="bold" if bold else "normal", color=color or S.INK, zorder=z, linespacing=1.25); return t

    def arrow(self, p, q, via=(), label=None, lx=0, ly=0, ls="-", color=None, lfs=7.0, lha="center", head=True, z=1):
        pts = [p, *via, q]; c = color or S.INK2
        for a, b in zip(pts[:-2], pts[1:-1]): self.ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.1, ls=ls, zorder=z, solid_capstyle="butt")
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=9, lw=1.1, color=c, ls=ls, zorder=z, shrinkA=0, shrinkB=0))
        if label:
            m = pts[len(pts) // 2 - 1], pts[len(pts) // 2]; self.text((m[0][0] + m[1][0]) / 2 + lx, (m[0][1] + m[1][1]) / 2 + ly, label, fs=lfs, ha=lha, color=S.INK2)

    def check(self, name=""):
        self.fig.canvas.draw(); r = self.fig.canvas.get_renderer(); bad = []
        for p, ts, lab in self.items:
            bb = p.get_window_extent(r)
            for t in ts:
                tb = t.get_window_extent(r)
                if tb.x0 < bb.x0 - 1 or tb.x1 > bb.x1 + 1 or tb.y0 < bb.y0 - 1 or (tb.y1 > bb.y1 + 1 and p.get_facecolor()[:3] != (0.98, 0.98, 0.98)): bad.append(lab.split("\n")[0])
        fig_bb = self.fig.bbox
        for t in self.ax.texts:
            tb = t.get_window_extent(r)
            if tb.x0 < fig_bb.x0 - 1 or tb.x1 > fig_bb.x1 + 1 or tb.y0 < fig_bb.y0 - 1 or tb.y1 > fig_bb.y1 + 1: bad.append("EDGE: " + t.get_text()[:30])
        print(f"[{name}] text overflow:", bad if bad else "none"); return bad

    def save(self, stem: str, name=""):
        self.check(name); mf = S.min_font(self.fig)
        for ext in ("png", "pdf"): self.fig.savefig(f"{stem}.{ext}", dpi=300)
        plt.close(self.fig); return mf
