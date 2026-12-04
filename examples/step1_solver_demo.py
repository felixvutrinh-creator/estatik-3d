"""Schritt 1: Demo des Lösers.

Eine Kugelelektrode (1 V) in einem geerdeten Würfel, linke Hälfte mit eps_r = 4.
Zeigt einen Schnitt des Potentials, Äquipotentialflächen und den Konvergenzverlauf.

Aufruf:  .venv/bin/python examples/step1_solver_demo.py
"""

import sys
from pathlib import Path

# Projektordner zum Suchpfad, damit 'estatik' auch ohne Installation gefunden wird
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pyvista as pv

from estatik import EPS0, Grid3D, solve_potential

g = Grid3D(n=50, length=1.0)
X, Y, Z = g.mesh
electrode = (X - 0.5) ** 2 + (Y - 0.5) ** 2 + (Z - 0.5) ** 2 < 0.12**2
eps = np.where(X < 0.5, 4.0, 1.0) * EPS0  # F/m

res = solve_potential(eps, electrode, np.where(electrode, 1.0, 0.0), g.h)
print(f"Iterationen: {res.iterations}, konvergiert: {res.converged}, "
      f"letzte Änderung: {res.max_update:.2e} V")

mesh = pv.ImageData(dimensions=g.shape, spacing=(g.h,) * 3, origin=(g.origin,) * 3)
mesh.point_data["phi / V"] = res.phi.ravel(order="F")

pl = pv.Plotter(shape=(1, 2), window_size=(1400, 650))
pl.subplot(0, 0)
pl.add_text("Schnitt z = 0.5 m und Äquipotentialflächen", font_size=10)
pl.add_mesh(mesh.slice(normal="z"), scalars="phi / V", cmap="viridis")
pl.add_mesh(mesh.contour([0.2, 0.4, 0.6], scalars="phi / V"), opacity=0.35, cmap="viridis")
pl.add_mesh(mesh.outline(), color="gray")

pl.subplot(0, 1)
chart = pv.Chart2D(x_label="Iteration", y_label="log10 max |delta phi| / V")
chart.line(np.arange(1, len(res.history) + 1), np.log10(res.history))
pl.add_chart(chart)
pl.show()
