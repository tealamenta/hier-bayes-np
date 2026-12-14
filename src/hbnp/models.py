"""Simulated hierarchical models with a known common distribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NormalNormal:
    """Two-level Gaussian model.

    Each group ``j`` has a mean ``theta_j`` drawn from the common
    distribution ``N(mu, tau**2)``, and its observations are drawn from
    ``N(theta_j, sigma**2)``.

    Parameters
    ----------
    mu : float
        Mean of the common distribution.
    tau : float
        Standard deviation of the group means (between-group spread).
    sigma : float
        Standard deviation of the observations within a group.
    """

    mu: float = 0.0
    tau: float = 1.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if self.tau < 0:
            raise ValueError("tau must be non-negative")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    def sample_groups(
        self, m: int, n: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``m`` groups of ``n`` observations.

        Parameters
        ----------
        m : int
            Number of groups.
        n : int
            Number of observations per group (may be 0).
        rng : numpy.random.Generator
            Source of randomness.

        Returns
        -------
        theta : ndarray of shape (m,)
            Group means.
        y : ndarray of shape (m, n)
            Observations.
        """
        if m < 1 or n < 0:
            raise ValueError("need m >= 1 and n >= 0")
        theta = self.mu + self.tau * rng.standard_normal(m)
        y = theta[:, None] + self.sigma * rng.standard_normal((m, n))
        return theta, y
