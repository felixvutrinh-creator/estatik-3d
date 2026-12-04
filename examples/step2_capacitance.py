"""Schritt 2: Was bedeutet Kapazität? Vier Diagramme zum Kugelkondensator.

a) C ist die Steigung der Geraden Q(U): Ladung pro Volt.
b) C hängt nur von Geometrie und Material ab: C über r_a / r_i, Grenzfall r_a -> unendlich.
c) D und E radial: D unabhängig vom Material, E um eps_r kleiner.
d) Numerik gegen Analytik: Abweichung über dem Gitterabstand h.

Linien: analytisch. Punkte: numerische Gegenrichtung (U -> phi -> E -> D -> Q -> C).

Aufruf:  .venv/bin/python examples/step2_capacitance.py
"""

import sys
from pathlib import Path

# Projektordner zum Suchpfad, damit 'estatik' auch ohne Installation gefunden wird
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from estatik.constants import EPS0
from estatik.spherical import SphericalCapacitor

R_I = 0.015  # m
fig, ax = plt.subplot_mosaic([["a", "b", "d"], ["D", "E", "T"]], figsize=(18, 10))
fig.suptitle("Kugelkondensator: Was ist Kapazität?", fontsize=15, weight="bold")

# a) Q(U)-Geraden
a = ax["a"]
caps = [
    ("r_a = 50 mm, eps_r = 1", SphericalCapacitor(R_I, 0.050, 1.0), "#1f77b4"),
    ("r_a = 50 mm, eps_r = 3", SphericalCapacitor(R_I, 0.050, 3.0), "#d62728"),
    ("r_a = 30 mm, eps_r = 1 (engerer Spalt)", SphericalCapacitor(R_I, 0.030, 1.0), "#2ca02c"),
]
U = np.linspace(0, 200, 50)
U_pts = np.array([50.0, 100.0, 150.0, 200.0])
for label, cap, color in caps:
    a.plot(U, cap.C * U * 1e9, color=color, label=f"{label}:  C = {cap.C * 1e12:.2f} pF")
    for u in U_pts:
        sim = SphericalCapacitor(cap.r_i, cap.r_a, cap.eps_r, u).simulate(n=50)
        a.plot(u, sim.Q * 1e9, "o", color=color, ms=5)
cap = caps[0][1]
a.plot([100, 150, 150], [cap.C * 100e9, cap.C * 100e9, cap.C * 150e9], "k:", lw=1)
a.text(152, cap.C * 125e9, "ΔQ", va="center")
a.text(125, cap.C * 100e9 - 0.05, "ΔU", ha="center", va="top")
a.set_title("a) C = Q / U ist die Steigung: Ladung pro Volt")
a.set_xlabel("Spannung U / V")
a.set_ylabel("Ladung Q / nC")
a.legend(fontsize=8.5, loc="upper left")
a.text(0.97, 0.04, "doppelte Spannung -> doppelte Ladung\nVerhältnis Q/U bleibt gleich",
       transform=a.transAxes, ha="right", fontsize=9, color="dimgray")
a.grid(alpha=0.3)

# b) C über r_a / r_i
b = ax["b"]
ratio = np.linspace(1.15, 12, 400)
C_line = [SphericalCapacitor(R_I, R_I * k).C for k in ratio]
C_inf = 4 * np.pi * EPS0 * R_I
b.plot(ratio, np.array(C_line) * 1e12, color="#1f77b4", label="C = 4π ε r_a r_i / (r_a − r_i)")
b.axhline(C_inf * 1e12, color="k", ls="--", lw=1,
          label=f"r_a → ∞: freistehende Kugel, C = 4π ε r_i = {C_inf * 1e12:.2f} pF")
for k in (2.0, 2.5, 3.33, 4.0):
    sim = SphericalCapacitor(R_I, R_I * k).simulate(n=60)
    b.plot(k, sim.C * 1e12, "o", color="#1f77b4", ms=5)
b.set_ylim(0, 8)
b.set_title("b) C hängt nur von Geometrie (und Material) ab")
b.set_xlabel("r_a / r_i")
b.set_ylabel("C / pF")
b.annotate("enger Spalt:\nviel Ladung bei wenig Spannung\n-> C groß", xy=(1.4, 6.0), xytext=(2.6, 4.6),
           arrowprops=dict(arrowstyle="->"), fontsize=9)
b.annotate("Gegenelektrode weit weg:\nC sinkt, aber nicht auf 0", xy=(10, C_inf * 1e12 * 1.1),
           xytext=(6.5, 3.6), arrowprops=dict(arrowstyle="->"), fontsize=9)
b.legend(fontsize=8.5, loc="upper right")
b.grid(alpha=0.3)

# D und E radial für eps_r = 1 und 3, gleiche Spannung
axD, axE = ax["D"], ax["E"]
r = np.linspace(R_I, 0.05, 200)
for eps_r, ls, mk in ((1.0, "-", "o"), (3.0, "--", "s")):
    cap = SphericalCapacitor(R_I, 0.05, eps_r, U=100.0)
    sim = cap.simulate(n=50)
    j = k = sim.grid.n // 2  # Knoten auf der +x-Achse
    sel = (sim.grid.x > cap.r_i) & (sim.grid.x < cap.r_a)
    x = sim.grid.x[sel] * 1e3
    axD.plot(r * 1e3, cap.D(r) * 1e6, color="#2a5bd7", ls=ls, label=f"eps_r = {eps_r:g}")
    axD.plot(x, np.abs(sim.D[0, sel, j, k]) * 1e6, mk, color="#2a5bd7", ms=3.5)
    axE.plot(r * 1e3, cap.E(r) / 1e3, color="#e67e22", ls=ls, lw=3 - eps_r / 1.5,
             label=f"eps_r = {eps_r:g}")
    axE.plot(x, np.abs(sim.E[0, sel, j, k]) / 1e3, mk, color="#e67e22", ms=3.5, mfc="none")
axD.set_title("d) |D|(r) bei U = 100 V: mit eps_r = 3 dreimal so groß")
axD.set_xlabel("r / mm")
axD.set_ylabel("|D| / (µC/m²)")
axD.legend()
axD.grid(alpha=0.3)
axE.set_title("e) |E|(r) bei U = 100 V: für beide eps_r gleich")
axE.set_xlabel("r / mm")
axE.set_ylabel("|E| / (kV/m)")
axE.legend()
axE.grid(alpha=0.3)

T = ax["T"]
T.axis("off")
T.text(0.0, 1.0,
       "Merksätze\n\n"
       "C = Q / U  sagt, wie viel Ladung pro Volt\n"
       "auf die Elektroden passt.\n\n"
       "Bild: ein Wassertank. U ist die Füllhöhe,\n"
       "Q die Wassermenge, C die Grundfläche.\n"
       "Breiter Tank (großes C): viel Wasser bei\n"
       "wenig Höhe.\n\n"
       "C hängt NICHT von Q oder U ab, nur von\n"
       "  • Geometrie: enger Spalt -> großes C\n"
       "  • Material: eps_r größer -> C größer\n\n"
       "Warum mehr eps_r mehr Ladung erlaubt:\n"
       "Die gebundene Ladung im Dielektrikum\n"
       "schirmt einen Teil von Q ab. Für die\n"
       "gleiche Spannung passt also mehr Q drauf.\n\n"
       "Grenzfall r_a -> unendlich:\n"
       "freistehende Kugel, C = 4π eps r_i",
       va="top", fontsize=11, family="monospace",
       bbox=dict(boxstyle="round", fc="#f6f6f6", ec="#cccccc"))

# d) Konvergenz
d = ax["d"]
cap = SphericalCapacitor(R_I, 0.05, 1.0)
ns = [30, 40, 50, 65, 80, 100]
hs, errs = [], []
for n in ns:
    sim = cap.simulate(n=n)
    hs.append(sim.grid.h * 1e3)
    errs.append(sim.rel_error * 100)
d.plot(hs, errs, "o-", color="#8e44ad")
for h, e, n in zip(hs, errs, ns):
    d.annotate(f"{n}³", (h, e), textcoords="offset points", xytext=(5, -12), fontsize=8)
d.axhline(0, color="k", lw=0.8)
d.set_xlim(0, max(hs) * 1.1)
d.set_title("c) Numerik vs. Analytik: Abweichung von C")
d.set_xlabel("Gitterabstand h / mm")
d.set_ylabel("(C_num − C_ana) / C_ana  in %")
d.text(0.03, 0.06,
       "Die Kugeln bestehen aus Würfel-Treppenstufen.\n"
       "Die innere Kugel wirkt dadurch etwas kleiner, die äußere etwas größer:\n"
       "größerer effektiver Abstand -> C numerisch zu klein.\n"
       "Feineres Gitter (h -> 0) -> Abweichung -> 0.",
       transform=d.transAxes, fontsize=8.5, color="dimgray")
d.grid(alpha=0.3)

fig.tight_layout()
plt.show()
