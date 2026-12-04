"""Löser für die verallgemeinerte Poisson-Gleichung  div(eps grad phi) = -rho.

Diskretisierung (Finite Volumen auf dem Knotengitter)
-----------------------------------------------------
Für jeden inneren Knoten wird der Fluss von D = -eps grad phi durch die sechs
Seitenflächen seiner Kontrollzelle (Würfel der Kantenlänge h) bilanziert:

    sum_f eps_f (phi_nb - phi_0) / h * h^2  =  -rho_0 h^3

=>  phi_0 = ( sum_f eps_f phi_nb + rho_0 h^2 ) / sum_f eps_f

eps_f ist die Permittivität auf der Fläche zwischen zwei Knoten, gebildet als
harmonisches Mittel 2 e1 e2 / (e1 + e2). Das ist genau die Reihenschaltung zweier
halber Zellen: Liegt eine Materialgrenze mittig zwischen zwei Knoten, bleibt die
Normalkomponente von D an der Grenze exakt stetig.

Iteration: Rot-Schwarz-SOR, vollständig vektorisiert (keine Python-Schleifen über
Gitterpunkte). Knoten mit (i + j + k) gerade bzw. ungerade werden abwechselnd
aktualisiert; ihre Nachbarn haben jeweils die andere Farbe.

Randbedingungen: Dirichlet über eine Maske ``fixed``. Die Außenflächen des Gitters
werden immer als fest behandelt (sie haben nicht alle sechs Nachbarn).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_INNER = (slice(1, -1),) * 3


@dataclass
class SolveResult:
    """Ergebnis von :func:`solve_potential`.

    Attribute
    ---------
    phi : ndarray, Form (n, n, n)
        Potential in V.
    iterations : int
        Anzahl ausgeführter SOR-Iterationen (je eine rote + eine schwarze Halbiteration).
    converged : bool
        True, wenn das Konvergenzkriterium vor ``max_iter`` erreicht wurde.
    max_update : float
        Größte Potentialänderung der letzten Iteration in V.
    history : list[float]
        max_update je Iteration in V (für Konvergenzplots).
    """

    phi: np.ndarray
    iterations: int
    converged: bool
    max_update: float
    history: list[float] = field(default_factory=list, repr=False)


def harmonic_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Harmonisches Mittel 2ab/(a+b), Einheit wie a und b (hier F/m)."""
    return 2.0 * a * b / (a + b)


def optimal_omega(n: int) -> float:
    """Optimaler SOR-Relaxationsfaktor für den Laplace-Operator auf n Knoten je Achse."""
    return 2.0 / (1.0 + np.sin(np.pi / (n - 1)))


def solve_potential(
    eps: np.ndarray | float,
    fixed: np.ndarray,
    fixed_values: np.ndarray | float,
    h: float,
    rho: np.ndarray | float | None = None,
    phi0: np.ndarray | None = None,
    tol: float = 1e-7,
    max_iter: int = 20_000,
    omega: float | None = None,
) -> SolveResult:
    """Löst div(eps grad phi) = -rho mit Dirichlet-Werten auf ``fixed``.

    Parameter
    ---------
    eps : ndarray (n, n, n) oder float
        Absolute Permittivität eps0 * eps_r je Knoten in F/m. Muss > 0 sein.
    fixed : ndarray (n, n, n), bool
        True an Knoten mit vorgegebenem Potential (Elektroden). Die Außenflächen
        werden zusätzlich immer festgehalten.
    fixed_values : ndarray (n, n, n) oder float
        Potential in V; wird nur an ``fixed``-Knoten und auf dem Außenrand verwendet.
    h : float
        Gitterabstand in m.
    rho : ndarray (n, n, n), float oder None
        Raumladungsdichte in C/m^3 (Standard 0).
    phi0 : ndarray (n, n, n) oder None
        Startwert in V (Standard: fixed_values auf festen Knoten, sonst 0).
    tol : float
        Abbruch, wenn max |phi_neu - phi_alt| < tol * scale. scale ist der größte
        Betrag der Randwerte in V (mindestens 1 V, falls alle Randwerte 0 sind).
        tol ist also dimensionslos (relativ).
    max_iter : int
        Höchstzahl an Iterationen.
    omega : float oder None
        SOR-Faktor in (0, 2). None = :func:`optimal_omega`.

    Rückgabe
    --------
    SolveResult
    """
    fixed = np.asarray(fixed, dtype=bool)
    shape = fixed.shape
    if fixed.ndim != 3 or min(shape) < 3:
        raise ValueError("fixed muss ein 3D-Feld mit mindestens 3 Knoten je Achse sein.")

    eps = np.broadcast_to(np.asarray(eps, dtype=float), shape)
    if np.any(eps <= 0):
        raise ValueError("eps muss überall positiv sein.")
    values = np.broadcast_to(np.asarray(fixed_values, dtype=float), shape)
    # rho * h^2 der inneren Knoten, in C/m (geteilt durch F/m ergibt V)
    rho_h2 = (
        0.0
        if rho is None
        else np.broadcast_to(np.asarray(rho, dtype=float), shape)[_INNER] * h**2
    )

    # Außenrand immer fest
    fixed = fixed.copy()
    fixed[0], fixed[-1] = True, True
    fixed[:, 0], fixed[:, -1] = True, True
    fixed[:, :, 0], fixed[:, :, -1] = True, True

    phi = np.zeros(shape) if phi0 is None else np.array(phi0, dtype=float)
    phi[fixed] = values[fixed]

    # Flächen-Permittivitäten der inneren Knoten zu ihren sechs Nachbarn, in F/m
    c = eps[_INNER]
    a_xm = harmonic_mean(c, eps[:-2, 1:-1, 1:-1])
    a_xp = harmonic_mean(c, eps[2:, 1:-1, 1:-1])
    a_ym = harmonic_mean(c, eps[1:-1, :-2, 1:-1])
    a_yp = harmonic_mean(c, eps[1:-1, 2:, 1:-1])
    a_zm = harmonic_mean(c, eps[1:-1, 1:-1, :-2])
    a_zp = harmonic_mean(c, eps[1:-1, 1:-1, 2:])
    a_sum = a_xm + a_xp + a_ym + a_yp + a_zm + a_zp

    # Rot-Schwarz-Masken der inneren Knoten, ohne feste Knoten
    i, j, k = np.indices(c.shape)
    free = ~fixed[_INNER]
    red = free & ((i + j + k) % 2 == 0)
    black = free & ((i + j + k) % 2 == 1)

    if omega is None:
        omega = optimal_omega(max(shape))
    if not 0.0 < omega < 2.0:
        raise ValueError("omega muss in (0, 2) liegen.")

    scale = max(float(np.max(np.abs(values[fixed]))), 1.0)
    threshold = tol * scale
    inner = phi[_INNER]  # View: Schreiben aktualisiert phi
    history: list[float] = []
    converged = False
    max_update = np.inf

    for it in range(1, max_iter + 1):
        max_update = 0.0
        for color in (red, black):
            gs = (
                a_xm * phi[:-2, 1:-1, 1:-1]
                + a_xp * phi[2:, 1:-1, 1:-1]
                + a_ym * phi[1:-1, :-2, 1:-1]
                + a_yp * phi[1:-1, 2:, 1:-1]
                + a_zm * phi[1:-1, 1:-1, :-2]
                + a_zp * phi[1:-1, 1:-1, 2:]
                + rho_h2
            ) / a_sum
            delta = omega * (gs[color] - inner[color])
            inner[color] += delta
            if delta.size:
                max_update = max(max_update, float(np.max(np.abs(delta))))
        history.append(max_update)
        if max_update < threshold:
            converged = True
            break

    return SolveResult(phi=phi, iterations=it, converged=converged,
                       max_update=max_update, history=history)
