"""Schritt 2: Kugelkondensator in 3D, eine Ansicht pro Pipeline-Stufe.

Numerische Gegenrichtung:  U -> phi -> E = -grad phi -> D = eps E -> Q (Gauß-Würfel) -> C = Q/U
Mit eps_r = 3, damit die Polarisation sichtbar wird.

Oben:  1 phi   2 E   3 D und eps0 E im Vergleich (Differenz = P)
Unten: freie Ladung div D,  gebundene Ladung -div P,  4 Hüllfläche -> Q -> C

Aufruf:  .venv/bin/python examples/step2_sphere_3d.py [n]
Maus: drehen, Mausrad: zoomen. Ansichten derselben Art sind gekoppelt.
"""

import sys
from pathlib import Path

# Projektordner zum Suchpfad, damit 'estatik' auch ohne Installation gefunden wird
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pyvista as pv

from estatik.constants import EPS0
from estatik.spherical import SphericalCapacitor
from estatik.viz import MM, arrows_in_plane, divergence, to_image

n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
cap = SphericalCapacitor(r_i=0.015, r_a=0.05, eps_r=3.0, U=100.0)
sim = cap.simulate(n=n)
g = sim.grid
gap = ~(sim.inner | sim.outer)

rho_free = divergence(sim.D, g.h)    # div D  = freie Ladungsdichte, C/m^3
rho_bound = -divergence(sim.P, g.h)  # -div P = gebundene Ladungsdichte, C/m^3
img = to_image(g, phi=sim.phi, rho_free=rho_free * 1e6, rho_bound=rho_bound * 1e6)

print(f"C analytisch: {cap.C * 1e12:.3f} pF")
print(f"C numerisch : {sim.C * 1e12:.3f} pF  ({sim.rel_error * 100:+.2f} %)")
print(f"Q frei {sim.Q * 1e9:.3f} nC, gebunden {sim.Q_bound * 1e9:.3f} nC, "
      f"gesamt (sieht E) {sim.Q_total * 1e9:.3f} nC = Q/eps_r")

# Elektroden als glatte Flächen (Isoflächen von r), untere Hälften unter der Schnittebene
r_img = to_image(g, r=sim.r * MM)
inner_full = r_img.contour([cap.r_i * MM], scalars="r")
outer_full = r_img.contour([cap.r_a * MM], scalars="r")
inner_low = inner_full.clip("z", invert=True)
outer_low = outer_full.clip("z", invert=True)
ring_i = inner_full.slice("z")
ring_a = outer_full.slice("z")

# Gauß-Hüllkugel mit D·n, vorne aufgeschnitten
R = sim.gauss_radius * MM
hull = pv.Sphere(radius=R, theta_resolution=90, phi_resolution=60)
hull = hull.sample(to_image(g, D=sim.D * 1e6))
hull["D·n"] = np.sum(hull["D"] * hull.points / R, axis=1)
hull = hull.clip_box((0, 2 * R, -2 * R, 0, 0, 2 * R), invert=True)
# Normalenpfeile auf der Hüllkugel (Richtung von dA)
dirs = pv.Sphere(radius=R, theta_resolution=14, phi_resolution=8).clip_box(
    (0, 2 * R, -2 * R, 0, 0, 2 * R), invert=True)
dirs["n"] = dirs.points / R
dA_arrows = dirs.glyph(orient="n", scale=False, factor=6.0)

E_arrows = arrows_in_plane(g, sim.E, gap, step=3, uniform=True)
# D und eps0 E auf einem Ring r = r_ring: alle Pfeile einer Hälfte gleich lang
r_ring = 0.5 * (cap.r_i + cap.r_a)
ring = gap & (np.abs(sim.r - r_ring) < 0.6 * g.h)
D_scale = 14.0 / cap.D(r_ring)  # mm pro (C/m^2): D-Pfeil 14 mm lang
X = g.mesh[0]
D_arrows = arrows_in_plane(g, sim.D, ring & (X < -g.h), step=2, scale=D_scale)
e0E_arrows = arrows_in_plane(g, EPS0 * sim.E, ring & (X > g.h), step=2, scale=D_scale)
ring_mid = pv.Circle(radius=r_ring * MM, resolution=120).extract_feature_edges()

pv.global_theme.font.color = "black"
pl = pv.Plotter(shape=(2, 3), window_size=(1800, 1100), border=False)
bar = dict(vertical=True, position_x=0.88, position_y=0.15, height=0.6, width=0.05,
           title_font_size=12, label_font_size=11, fmt="%.3g")
top_zoom = 1.1


def top_view(title, zoom=top_zoom):
    pl.add_text(title, font_size=11)
    pl.add_mesh(ring_i, color="#c0392b", line_width=3)
    pl.add_mesh(ring_a, color="#2c3e50", line_width=3)
    pl.view_xy()
    pl.camera.zoom(zoom)


# 1  phi: 3D-Ansicht
pl.subplot(0, 0)
pl.add_text("1  U vorgeben -> phi\nSchnitt z = 0 und Äquipotentialflächen", font_size=11)
pl.add_mesh(img.slice("z"), scalars="phi", cmap="viridis", clim=(0, cap.U),
            scalar_bar_args={**bar, "title": "phi / V"})
pl.add_mesh(img.contour([25, 50, 75], scalars="phi").clip("y", invert=False),
            scalars="phi", cmap="viridis", clim=(0, cap.U), opacity=0.45, show_scalar_bar=False)
pl.add_mesh(inner_low, color="#c0392b")
pl.add_mesh(outer_low, color="#5b7db1", opacity=0.15)
pl.camera_position = [(230, -230, 170), (0, 0, 0), (0, 0, 1)]

# 2  E: Richtung, Farbe = Betrag
pl.subplot(0, 1)
top_view("2  E = -grad phi\nRichtung (Pfeile), Betrag (Farbe), fällt mit 1/r²")
pl.add_mesh(E_arrows, scalars="Betrag", cmap="plasma", log_scale=True,
            scalar_bar_args={**bar, "title": "|E| / (V/m)"})

# 3  D und eps0 E, gleicher Maßstab
pl.subplot(0, 2)
top_view("3  links D = eps E,  rechts eps0 E  (gleicher Maßstab)\n"
         "D ist eps_r = 3x länger: die Differenz ist die Polarisation P")
pl.add_mesh(D_arrows, color="#2a5bd7")
pl.add_mesh(e0E_arrows, color="#2ca02c")
pl.add_mesh(ring_mid, color="lightgray", line_width=1)
pl.add_mesh(pv.Line((0, -55, 0), (0, 55, 0)), color="gray", line_width=1)

# Ladungsdichten, nah an der inneren Kugel
lim = np.percentile(np.abs(rho_free[gap | sim.inner]), 99.5) * 1e6
for col, name, title in (
    (0, "rho_free", "Freie Ladung  div D\nsitzt als Schicht auf der Elektrode (+Q)"),
    (1, "rho_bound", "Gebundene Ladung  -div P\nnegative Schicht direkt davor: schirmt 2/3 von Q ab"),
):
    pl.subplot(1, col)
    top_view(title, zoom=2.6)
    pl.add_mesh(img.slice("z"), scalars=name, cmap="RdBu_r", clim=(-lim, lim), lighting=False,
                scalar_bar_args={**bar, "title": "rho / (µC/m³)"})

# 4  Hüllfläche
pl.subplot(1, 2)
pl.add_text(f"4  Q = Hüllintegral D·dA über Kugel r = {R:.0f} mm  ->  C = Q/U\n"
            f"Q = {sim.Q * 1e9:.3f} nC,  C = {sim.C * 1e12:.2f} pF  "
            f"(analytisch {cap.C * 1e12:.2f} pF, {sim.rel_error * 100:+.1f} %)\n"
            f"D·n ist auf der ganzen Kugel gleich (Symmetrie) -> Q = D · 4πr²", font_size=11)
pl.add_mesh(dA_arrows, color="#555555")
pl.add_mesh(hull, scalars="D·n", cmap="YlOrRd", opacity=0.85, clim=(0, 1.3 * hull["D·n"].max()),
            scalar_bar_args={**bar, "title": "D·n / (µC/m²)"})
pl.add_mesh(inner_full, color="#c0392b")
pl.add_mesh(outer_low, color="#5b7db1", opacity=0.15)
pl.camera_position = [(230, -230, 170), (0, 0, 0), (0, 0, 1)]

pl.show()
