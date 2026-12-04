"""Kartesisches, äquidistantes 3D-Gitter."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Grid3D:
    """Würfelförmiges Gitter mit n^3 Knoten auf [origin, origin + length]^3.

    Parameter
    ---------
    n : int
        Knoten pro Achse (Standard 50, also 50^3 Knoten).
    length : float
        Kantenlänge des Würfels in m.
    origin : float
        Koordinate der unteren Ecke in m (gleich für x, y, z).

    Attribute
    ---------
    h : float
        Gitterabstand in m, h = length / (n - 1).
    x, y, z : ndarray, Form (n,)
        Knotenkoordinaten je Achse in m.
    X, Y, Z : ndarray, Form (n, n, n)
        Knotenkoordinaten als 3D-Felder in m (Indexreihenfolge i, j, k = x, y, z).
    """

    n: int = 50
    length: float = 1.0
    origin: float = 0.0
    h: float = field(init=False)
    x: np.ndarray = field(init=False, repr=False)
    y: np.ndarray = field(init=False, repr=False)
    z: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n < 3:
            raise ValueError("n muss mindestens 3 sein (sonst gibt es keine inneren Knoten).")
        if self.length <= 0:
            raise ValueError("length muss positiv sein.")
        self.x = np.linspace(self.origin, self.origin + self.length, self.n)
        self.y = self.x.copy()
        self.z = self.x.copy()
        self.h = self.length / (self.n - 1)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Form der Knotenfelder (n, n, n)."""
        return (self.n, self.n, self.n)

    @property
    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, Y, Z) als 3D-Felder in m, indexing='ij'."""
        return np.meshgrid(self.x, self.y, self.z, indexing="ij")

    def boundary_mask(self) -> np.ndarray:
        """Bool-Feld, True auf allen sechs Außenflächen des Würfels."""
        m = np.zeros(self.shape, dtype=bool)
        m[0, :, :] = m[-1, :, :] = True
        m[:, 0, :] = m[:, -1, :] = True
        m[:, :, 0] = m[:, :, -1] = True
        return m
