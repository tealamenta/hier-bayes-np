"""Closed-form error measures between Gaussian predictive laws."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def gaussian_kl(mean_p, var_p, mean_q, var_q) -> np.ndarray:
    """Kullback-Leibler divergence ``KL(N(p) || N(q))``.

    Parameters
    ----------
    mean_p, var_p : array_like
        Mean and variance of the first distribution.
    mean_q, var_q : array_like
        Mean and variance of the second distribution.

    Returns
    -------
    ndarray
        Divergence in nats, broadcast over the inputs.
    """
    mean_p, var_p = np.asarray(mean_p, float), np.asarray(var_p, float)
    mean_q, var_q = np.asarray(mean_q, float), np.asarray(var_q, float)
    if np.any(var_p <= 0) or np.any(var_q <= 0):
        raise ValueError("variances must be positive")
    ratio = var_p / var_q
    shift = (mean_p - mean_q) ** 2 / var_q
    return 0.5 * (ratio + shift - 1.0 - np.log(ratio))


def gaussian_log_loss(mean_true, var_true, mean_q, var_q) -> np.ndarray:
    """Return the expected logarithmic loss of ``N(q)`` under ``N(true)``.

    Parameters
    ----------
    mean_true, var_true : array_like
        Mean and variance of the data-generating distribution.
    mean_q, var_q : array_like
        Mean and variance of the predictive distribution.

    Returns
    -------
    ndarray
        ``E[-log q(Y)]`` in nats.
    """
    mean_true = np.asarray(mean_true, float)
    var_true = np.asarray(var_true, float)
    mean_q, var_q = np.asarray(mean_q, float), np.asarray(var_q, float)
    if np.any(var_true <= 0) or np.any(var_q <= 0):
        raise ValueError("variances must be positive")
    spread = var_true + (mean_true - mean_q) ** 2
    return 0.5 * np.log(2.0 * np.pi * var_q) + spread / (2.0 * var_q)


def context_error(tau: float, sigma: float, n_new: int) -> float:
    """Return the expected error of the oracle due to the finite context.

    For the Gaussian two-level model this is the expectation, over the
    group mean and the context, of ``KL(N(theta, sigma**2) || oracle)``.
    It equals ``0.5 * log(1 + v / sigma**2)`` where
    ``v = tau**2 * sigma**2 / (sigma**2 + n_new * tau**2)`` is the
    posterior variance of the group mean.

    Parameters
    ----------
    tau : float
        Between-group standard deviation.
    sigma : float
        Within-group standard deviation.
    n_new : int
        Number of observations of the new group.

    Returns
    -------
    float
        Context error in nats; it does not depend on any learned model.
    """
    if tau < 0 or sigma <= 0 or n_new < 0:
        raise ValueError("need tau >= 0, sigma > 0 and n_new >= 0")
    post_var = tau**2 * sigma**2 / (sigma**2 + n_new * tau**2)
    return float(0.5 * np.log1p(post_var / sigma**2))


def interval_coverage(
    mean_true, var_true, mean_q, var_q, level: float = 0.9
) -> np.ndarray:
    """Probability that the central interval of ``N(q)`` covers the data.

    Parameters
    ----------
    mean_true, var_true : array_like
        Mean and variance of the data-generating distribution.
    mean_q, var_q : array_like
        Mean and variance of the predictive distribution.
    level : float
        Nominal level of the central predictive interval.

    Returns
    -------
    ndarray
        Actual coverage; equal to ``level`` when both laws coincide.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    mean_true = np.asarray(mean_true, float)
    sd_true = np.sqrt(np.asarray(var_true, float))
    mean_q = np.asarray(mean_q, float)
    half = norm.ppf(0.5 + level / 2.0) * np.sqrt(np.asarray(var_q, float))
    upper = (mean_q + half - mean_true) / sd_true
    lower = (mean_q - half - mean_true) / sd_true
    return norm.cdf(upper) - norm.cdf(lower)


def predictive_clt_variance(means) -> np.ndarray:
    """Epistemic variance read off a sequence of predictive means.

    Follows the predictive central limit theorem of Fortini et al.
    (2026) with rate ``gamma = 1``: when a predictor is fed a context
    one observation at a time, the posterior of the quantity it
    converges to is approximately Gaussian, centred on the current
    prediction, with variance ``V_n / n`` where
    ``V_n = (1 / n) * sum_k k**2 * (g_k - g_{k-1})**2``. Only the
    successive predictions are needed, not the model behind them.

    The theorem is stated for bounded observations and a distribution
    function; using it for the mean of a Gaussian group, as this
    project does, is an extrapolation checked by simulation.

    Parameters
    ----------
    means : array_like of shape (..., n + 1)
        Predictive means ``g_0, ..., g_n`` after 0, ..., n observations.

    Returns
    -------
    ndarray of shape (...)
        ``V_n / n``, the estimated variance of the limit given the
        ``n`` observations.
    """
    means = np.asarray(means, dtype=float)
    n = means.shape[-1] - 1
    if n < 1:
        raise ValueError("need at least two successive predictions")
    steps = np.arange(1, n + 1)
    updates = np.diff(means, axis=-1)
    return (steps**2 * updates**2).sum(axis=-1) / n**2
