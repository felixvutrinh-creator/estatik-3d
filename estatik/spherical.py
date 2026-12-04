"""Kugelkondensator: analytische Pipeline Q -> D -> E -> U -> C und numerische Gegenrichtung."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import EPS0
from .fields import displacement, electric_field, polarization, region_flux
from .grid import Grid3D
from .solver import SolveResult, solve_potential


@dataclass
class SphericalCapacitor:
    """Innere Vollkugel (Radius r_i, Potential U) in einer geerdeten Kugelschale (Radius r_a).

    Parameter
    ---------
    r_i, r_a : float
        Radien in m, 0 < r_i < r_a.
    eps_r : float
        Relative Permittivität des Dielektrikums zwischen den Kugeln (dimensionslos).
    U : float
        Spannung zwischen innerer und äußerer Elektrode in V.
    """

    r_i: float = 0.015
    r_a: float = 0.05
    eps_r: float = 1.0
    U: float = 100.0

    def __post_init__(self) -> None:
        if not 0 < self.r_i < self.r_a:
            raise ValueError("Es muss 0 < r_i < r_a gelten.")
        if self.eps_r <= 0:
            raise ValueError("eps_r muss positiv sein.")

    @property
    def eps(self) -> float:
        """Absolute Permittivität eps0 eps_r in F/m."""
        return EPS0 * self.eps_r

    # ---------- analytisch ----------
    @property
    def C(self) -> float:
        """C = 4 pi eps r_a r_i / (r_a - r_i) in F."""
        return 4 * np.pi * self.eps * self.r_a * self.r_i / (self.r_a - self.r_i)

    @property
    def Q(self) -> float:
        """Ladung der inneren Kugel Q = C U in C."""
        return self.C * self.U

    def D(self, r):
        """|D|(r) = Q / (4 pi r^2) in C/m^2 für r_i <= r <= r_a."""
        return self.Q / (4 * np.pi * np.asarray(r) ** 2)

    def E(self, r):
        """|E|(r) = Q / (4 pi eps r^2) in V/m für r_i <= r <= r_a."""
        return self.D(r) / self.eps

    def phi(self, r):
        """phi(r) in V: U innen, 0 außen, dazwischen U (1/r - 1/r_a) / (1/r_i - 1/r_a)."""
        r = np.asarray(r, dtype=float)
        inner = self.U * (1 / r - 1 / self.r_a) / (1 / self.r_i - 1 / self.r_a)
        return np.where(r <= self.r_i, self.U, np.where(r >= self.r_a, 0.0, inner))

    # ---------- numerisch ----------
    def default_gauss_radius(self) -> float:
        """Radius der Gauß-Kugel in m: geometrisches Mittel sqrt(r_i r_a), liegt im Spalt."""
        return float(np.sqrt(self.r_i * self.r_a))

    def simulate(self, n: int = 50, tol: float = 1e-7, gauss_radius: float | None = None
                 ) -> "SphereSimulation":
        """Numerische Gegenrichtung: U -> phi -> E -> D -> Q (Gauß-Würfel) -> C = Q/U.

        n ist die Knotenzahl je Achse. Das Gitter ist ein Würfel der Kantenlänge
        2.1 r_a mit Mittelpunkt im Ursprung. Die Kugeln werden als Treppenstufen aus
        Gitterknoten dargestellt.

        Hüllfläche ist eine Kugel mit Radius gauss_radius (m, Standard sqrt(r_i r_a)),
        auf dem Gitter als Oberfläche aller Knoten mit r <= gauss_radius.
        """
        grid = Grid3D(n=n, length=2.1 * self.r_a, origin=-1.05 * self.r_a)
        X, Y, Z = grid.mesh
        r = np.sqrt(X**2 + Y**2 + Z**2)
        inner = r <= self.r_i
        outer = r >= self.r_a
        eps = np.full(grid.shape, self.eps)
        values = np.where(inner, self.U, 0.0)

        res = solve_potential(eps, inner | outer, values, grid.h, tol=tol)
        E = electric_field(res.phi, grid.h)
        D = displacement(E, eps)
        P = polarization(E, eps)

        R = self.default_gauss_radius() if gauss_radius is None else gauss_radius
        region = r <= R
        if not (region >= inner).all() or (region & outer).any():
            raise ValueError("Die Gauß-Kugel muss zwischen r_i und r_a liegen.")
        Q_free = region_flux(res.phi, eps, grid.h, region)
        Q_total = region_flux(res.phi, EPS0, grid.h, region)

        return SphereSimulation(
            cap=self, grid=grid, r=r, inner=inner, outer=outer, eps=eps, solve=res,
            phi=res.phi, E=E, D=D, P=P, gauss_radius=R, Q=Q_free, Q_total=Q_total,
            C=Q_free / self.U,
        )


@dataclass
class SphereSimulation:
    """Ergebnis von :meth:`SphericalCapacitor.simulate`.

    phi in V, E in V/m, D und P in C/m^2, r in m, Q und Q_total in C, C in F.
    Q ist die freie Ladung der inneren Kugel (Fluss von D), Q_total die gesamte
    eingeschlossene Ladung, also frei + gebunden (Fluss von eps0 E).
    gauss_radius ist der Radius der Hüllfläche in m.
    """

    cap: SphericalCapacitor
    grid: Grid3D
    r: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    eps: np.ndarray
    solve: SolveResult
    phi: np.ndarray
    E: np.ndarray
    D: np.ndarray
    P: np.ndarray
    gauss_radius: float
    Q: float
    Q_total: float
    C: float

    @property
    def Q_bound(self) -> float:
        """Gebundene Polarisationsladung an der inneren Kugel in C (negativ für Q > 0)."""
        return self.Q_total - self.Q

    @property
    def rel_error(self) -> float:
        """Relative Abweichung (C_num - C_ana) / C_ana."""
        return (self.C - self.cap.C) / self.cap.C
