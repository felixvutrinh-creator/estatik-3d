"""Hilfsfunktionen für PyVista-Visualisierungen. Längen werden in mm angezeigt."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from .grid import Grid3D

MM = 1e3  # m -> mm


def to_image(grid: Grid3D, **fields: np.ndarray) -> pv.ImageData:
    """Gitter als pv.ImageData in mm. Skalare Felder (n,n,n), Vektorfelder (3,n,n,n)."""
    img = pv.ImageData(dimensions=grid.shape, spacing=(grid.h * MM,) * 3,
                       origin=(grid.origin * MM,) * 3)
    for name, a in fields.items():
        if a.ndim == 4:
            img.point_data[name] = np.column_stack([c.ravel(order="F") for c in a])
        else:
            img.point_data[name] = a.ravel(order="F")
    return img


def arrows_in_plane(grid: Grid3D, vec: np.ndarray, mask: np.ndarray, k: int | None = None,
                    step: int = 3, scale: float | None = None, uniform: bool = False
                    ) -> pv.PolyData:
    """Pfeile eines Vektorfelds (3,n,n,n) in der Ebene z-Index k, jeder step-te Knoten in mask.

    uniform=True: alle Pfeile gleich lang (step * h), nur Richtung und Farbe zählen.
    Sonst Länge = |v| * scale in mm; scale=None wählt den längsten Pfeil = 1.6 step h.
    Gleiches scale für zwei Felder macht ihre Pfeile direkt vergleichbar.
    Farbe ('Betrag') ist immer |v| in der Einheit von vec.
    """
    k = grid.n // 2 if k is None else k
    ii, jj = np.meshgrid(np.arange(0, grid.n, step), np.arange(0, grid.n, step), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    keep = mask[ii, jj, k]
    ii, jj = ii[keep], jj[keep]
    pts = np.column_stack([grid.x[ii], grid.y[jj], np.full(ii.size, grid.z[k])]) * MM
    v = vec[:, ii, jj, k].T.copy()
    v[:, 2] = 0.0  # nur Komponenten in der Ebene
    mag = np.linalg.norm(v, axis=1)
    cell = step * grid.h * MM
    pd = pv.PolyData(pts)
    pd["v"] = v
    pd["Betrag"] = mag
    if uniform:
        pd["len"] = np.where(mag > 0, 0.9 * cell, 0.0)
    else:
        if scale is None:
            scale = 1.6 * cell / mag.max() if mag.max() > 0 else 0.0
        pd["len"] = mag * scale
    return pd.glyph(orient="v", scale="len", factor=1.0)


def divergence(vec: np.ndarray, h: float) -> np.ndarray:
    """div v mit zentralen Differenzen. vec (3,n,n,n), h in m; Einheit [v]/m."""
    return sum(np.gradient(vec[a], h, axis=a) for a in range(3))
