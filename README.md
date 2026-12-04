# estatik-3d

3D-Elektrostatik-Simulator in Python (NumPy, PyVista, pytest). Lernprojekt rund um die
Pipeline **Q → D → E → U → C**, numerisch in Gegenrichtung gerechnet:
U vorgeben → φ → E = −∇φ → D = εE → Q als Fluss durch eine Hüllfläche → C = Q/U.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Schritt 1: Gitter und Löser

- `estatik/grid.py`: `Grid3D(n=50, length=1.0)`, würfelförmiges Knotengitter, Abstand h = L/(n−1) in m.
- `estatik/solver.py`: `solve_potential(eps, fixed, fixed_values, h, rho=None, tol=1e-7)`
  löst ∇·(ε∇φ) = −ρ.
  - **Finite Volumen:** Für jede Kontrollzelle wird der Fluss von D durch ihre sechs Seitenflächen
    bilanziert. Das ist der Satz von Gauß im Kleinen.
  - **Variables ε:** Auf der Fläche zwischen zwei Knoten wird das harmonische Mittel
    2ε₁ε₂/(ε₁+ε₂) verwendet, also zwei halbe Zellen in Reihe. Dadurch ist die
    Normalkomponente von D an Materialgrenzen stetig.
  - **Iteration:** Rot-Schwarz-SOR, vektorisiert, mit optimalem ω = 2/(1+sin(π/(n−1))).
  - **Konvergenz:** Abbruch, wenn die größte Potentialänderung einer Iteration kleiner als
    `tol` × (größter Randwert) ist. Achtung: Die Änderung pro Iteration ist kleiner als der
    verbleibende Fehler, deshalb ist `tol` streng gewählt.
  - Die Außenflächen des Würfels liegen immer auf festem Potential (Dirichlet).
- Tests (`tests/test_solver.py`): linearer Plattenkondensator exakt, zwei Dielektrika in Reihe
  exakt, Konvergenzordnung 2 über eine konstruierte Lösung, innere Elektrode, Konvergenz-Flag.
- Demo: `.venv/bin/python examples/step1_solver_demo.py` zeigt eine Kugelelektrode in einem
  geerdeten Würfel mit halbseitigem Dielektrikum, Äquipotentialflächen und Konvergenzverlauf.
  Auf 50³ braucht der Löser etwa 120 Iterationen bzw. 0,4 s.
