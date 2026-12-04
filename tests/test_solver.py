"""Tests des Poisson-Lösers gegen analytische Lösungen."""

import numpy as np
import pytest

from estatik import EPS0, Grid3D, solve_potential


def test_grid_defaults():
    g = Grid3D()
    assert g.n == 50
    assert g.shape == (50, 50, 50)
    assert g.h == pytest.approx(1.0 / 49)
    assert g.boundary_mask().sum() == 50**3 - 48**3


def test_linear_potential_homogeneous():
    """Leerer Plattenkondensator: phi = U z / d ist auch diskret exakt."""
    g = Grid3D(n=21, length=0.01)
    U = 100.0
    _, _, Z = g.mesh
    exact = U * (Z - g.origin) / g.length
    res = solve_potential(EPS0, g.boundary_mask(), exact, g.h, tol=1e-10)
    assert res.converged
    assert np.max(np.abs(res.phi - exact)) < 1e-6 * U


def test_two_dielectrics_in_series():
    """Zwei Schichten eps1 | eps2 in Reihe, Grenze mittig zwischen zwei Knotenebenen.

    Analytisch: D_z ist stetig, also E1 eps1 = E2 eps2 und E1 d/2 + E2 d/2 = U.
    Mit harmonischem Flächenmittel ist die diskrete Lösung exakt.
    """
    g = Grid3D(n=20, length=1.0)  # Grenze z = 0.5 liegt zwischen Knoten 9 und 10
    U, d = 10.0, g.length
    e1, e2 = 2.0 * EPS0, 6.0 * EPS0
    _, _, Z = g.mesh
    eps = np.where(Z < d / 2, e1, e2)

    E1 = U / (d / 2 * (1 + e1 / e2))  # V/m
    E2 = E1 * e1 / e2
    exact = np.where(Z < d / 2, E1 * Z, E1 * d / 2 + E2 * (Z - d / 2))

    res = solve_potential(eps, g.boundary_mask(), exact, g.h, tol=1e-11)
    assert res.converged
    assert np.max(np.abs(res.phi - exact)) < 1e-7 * U


def _manufactured_error(n: int) -> float:
    """Fehler bei phi = sin(pi x) sin(pi y) sin(pi z) mit passendem rho."""
    g = Grid3D(n=n, length=1.0)
    X, Y, Z = g.mesh
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)  # V
    eps = 3.0 * EPS0
    rho = eps * 3 * np.pi**2 * exact  # C/m^3
    res = solve_potential(eps, g.boundary_mask(), 0.0, g.h, rho=rho, tol=1e-10)
    assert res.converged
    return float(np.max(np.abs(res.phi - exact)))


def test_second_order_convergence():
    """Halbierter Gitterabstand -> Fehler etwa geviertelt (Verfahren 2. Ordnung)."""
    e_coarse = _manufactured_error(11)  # h = 1/10
    e_fine = _manufactured_error(21)    # h = 1/20
    assert e_fine < 0.02
    assert e_coarse / e_fine == pytest.approx(4.0, rel=0.15)


def test_inner_electrode_and_not_converged_flag():
    """Innere Elektrode wird festgehalten; zu wenig Iterationen -> converged False."""
    g = Grid3D(n=15)
    fixed = np.zeros(g.shape, dtype=bool)
    fixed[7, 7, 7] = True
    values = np.zeros(g.shape)
    values[7, 7, 7] = 1.0

    res = solve_potential(EPS0, fixed, values, g.h, max_iter=3)
    assert not res.converged
    assert res.iterations == 3

    res = solve_potential(EPS0, fixed, values, g.h)
    assert res.converged
    assert res.phi[7, 7, 7] == 1.0
    assert 0.0 < res.phi[8, 7, 7] < 1.0
    assert np.all(res.phi[g.boundary_mask()] == 0.0)


def test_rejects_nonpositive_eps():
    g = Grid3D(n=5)
    with pytest.raises(ValueError):
        solve_potential(0.0, g.boundary_mask(), 0.0, g.h)
