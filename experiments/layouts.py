# -*- coding: utf-8 -*-
"""Additional synthetic layouts for the revision (transfer of the findings to other site plans).

The study of the paper uses one layout, UDN-40 (40 cells, irregular, nearest neighbour about 157 m median).  Two more are
generated here, deterministically, with the same per-cell path-loss statistics as UDN-40 (intercept and exponent are drawn
with replacement from the 40 fitted cells), so that only the geometry changes:

  PPP-60   60 cells at random in the box of UDN-40 (Poisson-like, minimum distance 60 m): denser, irregular
  HEX-30   hexagonal grid with 300 m inter-site distance, 30 cells: regular, sparser
"""
import numpy as np


class SynthMap:
    """Same attributes as hosim.radiomap.RadioMap that the simulator reads."""
    route = None

    def __init__(self, name, pos, A, n, box):
        self.name = name
        self.cells = list(range(len(pos)))
        self.cell_pos = np.asarray(pos, float)
        self.A_arr = np.asarray(A, float)
        self.n_arr = np.asarray(n, float)
        self.xmin, self.xmax, self.ymin, self.ymax = box

    def info(self):
        return f"{self.name}: cells={len(self.cells)} area={self.xmax-self.xmin:.0f}x{self.ymax-self.ymin:.0f} m"


def _pl(base, M, rng):
    ix = rng.integers(0, len(base.cells), M)
    return base.A_arr[ix], base.n_arr[ix]


def build(name, base):
    """base: the RadioMap of UDN-40."""
    rng = np.random.default_rng({"PPP-60": 60001, "HEX-30": 30001}[name])
    box = (base.xmin, base.xmax, base.ymin, base.ymax)
    if name == "PPP-60":
        pts = []
        while len(pts) < 60:
            p = np.array([rng.uniform(box[0], box[1]), rng.uniform(box[2], box[3])])
            if all(np.hypot(*(p - q)) >= 60.0 for q in pts):
                pts.append(p)
        pos = np.array(pts)
    else:
        isd = 300.0
        dx, dy = isd, isd * np.sqrt(3) / 2
        pts = []
        for r in range(-3, 4):
            for c in range(-4, 5):
                x = c * dx + (dx / 2 if r % 2 else 0.0)
                y = r * dy
                pts.append((x, y))
        pts = np.array(pts)
        # the 30 points closest to the centre of the box of UDN-40
        cx, cy = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
        pts = pts + np.array([cx, cy])
        order = np.argsort(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))
        pos = pts[order[:30]]
        box = (pos[:, 0].min() - 200.0, pos[:, 0].max() + 200.0, pos[:, 1].min() - 200.0, pos[:, 1].max() + 200.0)
    A, n = _pl(base, len(pos), rng)
    return SynthMap(name, pos, A, n, box)


LAYOUTS = ("PPP-60", "HEX-30")
