"""Abgeleitete Feldgrößen: E = -grad phi, D = eps E, P = D - eps0 E, Fluss durch Hüllflächen."""

from __future__ import annotations

import numpy as np

from .constants import EPS0
from .solver import harmonic_mean


def electric_field(phi: np.ndarray, h: float) -> np.ndarray:
    """E = -grad phi in V/m, Form (3, n, n, n) mit Komponenten (Ex, Ey, Ez).

    phi in V, h in m. Zentrale Differenzen im Inneren, einseitige am Rand.
    """
    return -np.stack(np.gradient(phi, h))


def displacement(E: np.ndarray, eps: np.ndarray | float) -> np.ndarray:
    """D = eps E in C/m^2. E in V/m (Form (3, ...)), eps in F/m."""
    return np.asarray(eps) * E


def polarization(E: np.ndarray, eps: np.ndarray | float) -> np.ndarray:
    """P = D - eps0 E = (eps - eps0) E in C/m^2.

    P ist die Dipoldichte im Material: ausgerichtete atomare Dipole.
    """
    return (np.asarray(eps) - EPS0) * E


def region_flux(phi: np.ndarray, eps: np.ndarray | float, h: float, region: np.ndarray) -> float:
    """Fluss von D = -eps grad phi nach außen durch die Oberfläche eines Knotenbereichs, in C.

    region ist ein Bool-Feld (n,n,n). Die Hüllfläche besteht aus allen Kontrollzellen-Flächen
    zwischen einem Knoten in region und einem Nachbarn außerhalb, liegt also mittig zwischen
    Knoten, genau dort, wo der Löser seine Flussbilanz aufstellt. Dadurch gilt der Satz von
    Gauß auch diskret: Der Fluss ist gleich der eingeschlossenen Ladung und hängt nicht von
    der Form der Fläche ab, solange zwischen zwei Flächen keine Ladung liegt.

    phi in V, eps in F/m (Feld oder Zahl), h in m. Mit eps = EPS0 ergibt sich die gesamte
    eingeschlossene Ladung (frei + gebunden), mit dem echten eps nur die freie Ladung.
    """
    phi = np.asarray(phi, dtype=float)
    eps = np.broadcast_to(np.asarray(eps, dtype=float), phi.shape)
    region = np.asarray(region, dtype=bool)
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any() \
            or region[:, :, 0].any() or region[:, :, -1].any():
        raise ValueError("Der Bereich darf den Gitterrand nicht berühren.")
    total = 0.0
    for axis in range(3):
        for shift in (1, -1):
            nb_phi = np.roll(phi, -shift, axis=axis)  # Nachbar in Richtung shift
            nb_eps = np.roll(eps, -shift, axis=axis)
            nb_in = np.roll(region, -shift, axis=axis)
            face = region & ~nb_in
            # D_n * Fläche = eps_f * (phi_innen - phi_außen)/h * h^2
            total += float(np.sum(harmonic_mean(eps[face], nb_eps[face])
                                  * (phi[face] - nb_phi[face]))) * h
    return total
