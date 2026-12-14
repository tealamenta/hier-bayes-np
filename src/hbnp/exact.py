"""Exact predictive distributions for the Gaussian two-level model.

Two predictors are provided for a new group with a few observations:

* the oracle, which knows the common distribution ``N(mu, tau**2)``;
* the empirical Bayes plug-in, which estimates ``(mu, tau**2)`` from
  ``m`` observed groups and then applies the oracle formula.

Averaged over groups and contexts, the oracle is the best possible
predictor under logarithmic loss, so the excess loss of any other
predictor over the oracle (its regret) is non-negative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianPredictive:
    """Gaussian predictive distribution for the next observation.

    Parameters
    ----------
    mean : ndarray
        Predictive mean.
    var : ndarray
        Predictive variance (uncertainty on the group mean plus noise).
    """

    mean: np.ndarray
    var: np.ndarray


def normal_predictive(
    mu, tau2, sigma: float, context: np.ndarray
) -> GaussianPredictive:
    """Predictive law of a new observation of a group given its context.

    The group mean has prior ``N(mu, tau2)`` and the context holds
    ``n_new`` observations of the group, each ``N(theta, sigma**2)``.

    Parameters
    ----------
    mu : float or ndarray
        Mean of the common distribution; broadcasts over the leading
        dimensions of ``context``.
    tau2 : float or ndarray
        Variance of the common distribution; 0 is allowed and means
        that all groups share the same mean.
    sigma : float
        Within-group standard deviation, assumed known.
    context : ndarray of shape (..., n_new)
        Observations of the new group; ``n_new`` may be 0.

    Returns
    -------
    GaussianPredictive
        With ``w = n_new * tau2 / (sigma**2 + n_new * tau2)``, the mean
        is ``w * ybar + (1 - w) * mu`` and the variance is
        ``tau2 * sigma**2 / (sigma**2 + n_new * tau2) + sigma**2``.
    """
    context = np.asarray(context, dtype=float)
    mu = np.asarray(mu, dtype=float)
    tau2 = np.asarray(tau2, dtype=float)
    if np.any(tau2 < 0):
        raise ValueError("tau2 must be non-negative")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    n_new = context.shape[-1]
    s2 = sigma**2
    denom = s2 + n_new * tau2
    weight = n_new * tau2 / denom
    ybar = context.mean(axis=-1) if n_new > 0 else 0.0
    mean = weight * ybar + (1.0 - weight) * mu
    var = tau2 * s2 / denom + s2
    mean, var = np.broadcast_arrays(mean, var)
    return GaussianPredictive(mean=mean.copy(), var=var.copy())


def empirical_bayes_fit(
    y: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the common distribution from observed groups.

    Method of moments with ``sigma`` known: the mean of the group
    averages estimates ``mu``, and their empirical variance minus
    ``sigma**2 / n`` estimates ``tau2``, truncated at 0.

    Parameters
    ----------
    y : ndarray of shape (..., m, n)
        Observations of ``m >= 2`` groups of ``n >= 1`` points; leading
        dimensions index independent replications.
    sigma : float
        Within-group standard deviation, assumed known.

    Returns
    -------
    mu_hat : ndarray of shape (...)
        Estimated mean of the common distribution.
    tau2_hat : ndarray of shape (...)
        Estimated variance of the common distribution.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim < 2:
        raise ValueError("y must have shape (..., m, n)")
    m, n = y.shape[-2], y.shape[-1]
    if m < 2 or n < 1:
        raise ValueError("need at least 2 groups of at least 1 point")
    group_means = y.mean(axis=-1)
    mu_hat = group_means.mean(axis=-1)
    spread = group_means.var(axis=-1, ddof=1)
    tau2_hat = np.maximum(spread - sigma**2 / n, 0.0)
    return mu_hat, tau2_hat


def plugin_regret_no_context(
    tau: float, sigma: float, n: int, m: int
) -> float:
    """Leading term of the plug-in regret for a group with no context.

    Without context both predictors are Gaussian, ``N(mu, tau**2 +
    sigma**2)`` for the oracle and the same with estimated parameters
    for the plug-in. A second-order expansion of the divergence around
    the true parameters, with ``Var(mu_hat) = a / m`` and
    ``Var(tau2_hat) ~ 2 * a**2 / m`` where ``a = tau**2 + sigma**2 / n``,
    gives ``(a / (2 * s) + a**2 / (2 * s**2)) / m`` with
    ``s = tau**2 + sigma**2``. The truncation of ``tau2_hat`` at 0 is
    ignored, so the formula is only accurate when ``m`` is large.

    Parameters
    ----------
    tau : float
        Between-group standard deviation.
    sigma : float
        Within-group standard deviation.
    n : int
        Observations per training group.
    m : int
        Number of training groups.

    Returns
    -------
    float
        Approximate regret in nats.
    """
    if tau < 0 or sigma <= 0 or n < 1 or m < 2:
        raise ValueError("need tau >= 0, sigma > 0, n >= 1 and m >= 2")
    spread = tau**2 + sigma**2 / n
    total = tau**2 + sigma**2
    return float((spread / (2 * total) + spread**2 / (2 * total**2)) / m)


def size_blind_regret(
    tau: float, sigma: float, train_sizes, n_new: int
) -> float:
    """Regret of the best predictor that ignores the context size.

    The predictor is Gaussian with mean ``a * ybar + (1 - a) * mu`` and
    a constant variance ``v``: it uses the context average but not the
    number of observations behind it. With context sizes drawn
    uniformly from ``train_sizes``, the expected logarithmic loss is
    minimal for ``a = tau**2 / (tau**2 + sigma**2 * h)``, where ``h``
    is the average of ``1 / n`` over the sizes, and
    ``v = tau**2 + sigma**2 - a * tau**2``. The function returns the
    expected divergence from the oracle to this predictor for a context
    of ``n_new`` observations.

    Parameters
    ----------
    tau : float
        Between-group standard deviation.
    sigma : float
        Within-group standard deviation.
    train_sizes : sequence of int
        Context sizes the predictor is tuned for, each at least 1.
    n_new : int
        Context size at which the regret is evaluated, at least 1.

    Returns
    -------
    float
        Regret in nats; 0 when ``train_sizes`` only contains ``n_new``.
    """
    sizes = np.asarray(list(train_sizes), dtype=float)
    if tau <= 0 or sigma <= 0:
        raise ValueError("tau and sigma must be positive")
    if sizes.size == 0 or sizes.min() < 1 or n_new < 1:
        raise ValueError("context sizes must be at least 1")
    t2, s2 = tau**2, sigma**2
    slope = t2 / (t2 + s2 * np.mean(1.0 / sizes))
    var = t2 + s2 - slope * t2
    weight = n_new * t2 / (s2 + n_new * t2)
    var_oracle = t2 * s2 / (s2 + n_new * t2) + s2
    shift = (weight - slope) ** 2 * (t2 + s2 / n_new)
    ratio = var_oracle / var
    return float(0.5 * (ratio + shift / var - 1.0 - np.log(ratio)))
