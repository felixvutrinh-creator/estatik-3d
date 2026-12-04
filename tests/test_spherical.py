"""Kugelkondensator: numerische Gegenrichtung gegen die analytische Pipeline."""

import numpy as np
import pytest

from estatik import EPS0
from estatik.spherical import SphericalCapacitor


@pytest.fixture(scope="module")
def sim():
    return SphericalCapacitor(r_i=0.015, r_a=0.05, eps_r=1.0, U=100.0).simulate(n=50)


def test_analytic_formulas():
    cap = SphericalCapacitor(r_i=0.02, r_a=0.05, eps_r=2.0, U=10.0)
    assert cap.C == pytest.approx(4 * np.pi * 2 * EPS0 * 0.05 * 0.02 / 0.03)
    # U = Integral E dr von r_i bis r_a (numerisch integriert)
    r = np.linspace(cap.r_i, cap.r_a, 20001)
    assert np.trapezoid(cap.E(r), r) == pytest.approx(cap.U, rel=1e-6)
    # Grenzfall r_a -> unendlich: freistehende Kugel
    far = SphericalCapacitor(r_i=0.02, r_a=1e6)
    assert far.C == pytest.approx(4 * np.pi * EPS0 * 0.02, rel=1e-6)


def test_capacitance_matches_analytic(sim):
    """Treppenstufen-Kugeln auf 50^3: Abweichung unter 7 %, numerisch kleiner (siehe README)."""
    assert sim.solve.converged
    assert -0.07 < sim.rel_error < 0


def test_finer_grid_is_more_accurate():
    cap = SphericalCapacitor()
    assert abs(cap.simulate(n=70).rel_error) < abs(cap.simulate(n=40).rel_error)


def test_gauss_independent_of_surface(sim):
    """Gauß: Jede Hüllkugel zwischen den Elektroden umschließt dieselbe Ladung."""
    cap = sim.cap
    qs = [cap.simulate(n=50, gauss_radius=R).Q for R in (0.018, 0.027, 0.045)]
    assert np.ptp(qs) < 1e-5 * abs(qs[0])


def test_narrow_gap():
    """Enger Spalt r_a = 2 r_i funktioniert auch."""
    s = SphericalCapacitor(r_i=0.015, r_a=0.03).simulate(n=50)
    assert abs(s.rel_error) < 0.1


def test_C_independent_of_U(sim):
    """Q ist proportional zu U, daher hängt C = Q/U nicht von U ab."""
    other = SphericalCapacitor(r_i=0.015, r_a=0.05, eps_r=1.0, U=250.0).simulate(n=50)
    assert other.Q == pytest.approx(2.5 * sim.Q, rel=1e-6)
    assert other.C == pytest.approx(sim.C, rel=1e-6)


def test_dielectric_scales_C_and_bound_charge(sim):
    """eps_r = 3: C verdreifacht sich, E 'sieht' nur Q/eps_r (gebundene Ladung schirmt ab)."""
    s3 = SphericalCapacitor(r_i=0.015, r_a=0.05, eps_r=3.0, U=100.0).simulate(n=50)
    assert s3.C == pytest.approx(3 * sim.C, rel=1e-6)
    assert s3.Q_total == pytest.approx(s3.Q / 3, rel=1e-6)
    assert s3.Q_bound == pytest.approx(-(1 - 1 / 3) * s3.Q, rel=1e-6)
    assert sim.Q_bound == pytest.approx(0.0, abs=1e-9 * sim.Q)


def test_radial_profiles(sim):
    """phi und |E| entlang des Radius stimmen mit der Analytik überein (abseits der Ränder)."""
    cap = sim.cap
    gap = (sim.r > cap.r_i + 2 * sim.grid.h) & (sim.r < cap.r_a - 2 * sim.grid.h)
    phi_err = np.max(np.abs(sim.phi[gap] - cap.phi(sim.r[gap]))) / cap.U
    assert phi_err < 0.06
    E_num = np.linalg.norm(sim.E, axis=0)[gap]
    assert np.median(np.abs(E_num / cap.E(sim.r[gap]) - 1)) < 0.06
