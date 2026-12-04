"""estatik: 3D-Elektrostatik-Simulator (Lernprojekt)."""

from .constants import EPS0
from .grid import Grid3D
from .solver import SolveResult, solve_potential

__all__ = ["EPS0", "Grid3D", "SolveResult", "solve_potential"]
