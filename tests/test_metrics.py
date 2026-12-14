import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from hbnp import (
    NormalNormal,
    context_error,
    gaussian_kl,
    gaussian_log_loss,
    interval_coverage,
    normal_predictive,
    predictive_clt_variance,
)


def test_kl_matches_numerical_integration():
    x = np.linspace(-40.0, 40.0, 400001)
    p, q = norm(0.5, 1.2), norm(-1.0, 2.0)
    expected = integrate.trapezoid(p.pdf(x) * (p.logpdf(x) - q.logpdf(x)), x)
    assert gaussian_kl(0.5, 1.44, -1.0, 4.0) == pytest.approx(expected)


def test_kl_is_zero_only_for_equal_laws():
    assert gaussian_kl(1.0, 2.0, 1.0, 2.0) == pytest.approx(0.0)
    assert gaussian_kl(1.0, 2.0, 1.1, 2.0) > 0
    assert gaussian_kl(1.0, 2.0, 1.0, 2.1) > 0


def test_log_loss_is_entropy_plus_kl():
    args = (0.3, 1.7, -0.4, 0.9)
    entropy = 0.5 * np.log(2 * np.pi * np.e * 1.7)
    assert gaussian_log_loss(*args) == pytest.approx(
        entropy + gaussian_kl(*args)
    )


@pytest.mark.parametrize("n_new", [0, 1, 5, 50])
def test_context_error_formula_against_simulation(n_new):
    model = NormalNormal(mu=0.4, tau=1.3, sigma=0.7)
    rng = np.random.default_rng(7)
    theta, context = model.sample_groups(400_000, n_new, rng)
    pred = normal_predictive(model.mu, model.tau**2, model.sigma, context)
    kl = gaussian_kl(theta, model.sigma**2, pred.mean, pred.var)
    expected = context_error(model.tau, model.sigma, n_new)
    assert kl.mean() == pytest.approx(expected, rel=0.02)


def test_context_error_decreases_with_context_size():
    values = [context_error(1.0, 1.0, k) for k in (0, 1, 2, 10, 100)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[-1] < 0.01


def test_oracle_is_calibrated_on_average():
    model = NormalNormal(mu=0.0, tau=2.0, sigma=1.0)
    rng = np.random.default_rng(8)
    theta, context = model.sample_groups(400_000, 3, rng)
    pred = normal_predictive(model.mu, model.tau**2, model.sigma, context)
    coverage = interval_coverage(theta, 1.0, pred.mean, pred.var, 0.9)
    assert coverage.mean() == pytest.approx(0.9, abs=0.002)


def test_coverage_of_a_too_narrow_predictive():
    assert interval_coverage(0.0, 1.0, 0.0, 1.0, 0.9) == pytest.approx(0.9)
    assert interval_coverage(0.0, 1.0, 0.0, 0.25, 0.9) < 0.7


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_coverage_rejects_bad_levels(level):
    with pytest.raises(ValueError):
        interval_coverage(0.0, 1.0, 0.0, 1.0, level)


def test_metrics_reject_non_positive_variances():
    with pytest.raises(ValueError):
        gaussian_kl(0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        gaussian_log_loss(0.0, 1.0, 0.0, -1.0)
    with pytest.raises(ValueError):
        context_error(1.0, 0.0, 3)


def test_predictive_clt_variance_on_a_hand_example():
    assert predictive_clt_variance([0.0, 1.0, 1.0]) == pytest.approx(0.25)


def test_predictive_clt_variance_needs_two_predictions():
    with pytest.raises(ValueError):
        predictive_clt_variance([0.3])


def test_predictive_clt_variance_recovers_the_posterior_variance():
    tau, sigma, n = 1.0, 1.0, 500
    rng = np.random.default_rng(4)
    theta = rng.normal(0.0, tau, 4000)
    y = rng.normal(theta[:, None], sigma, (theta.size, n))
    steps = np.arange(1, n + 1)
    weight = steps * tau**2 / (sigma**2 + steps * tau**2)
    means = weight * np.cumsum(y, axis=1) / steps
    means = np.concatenate([np.zeros((theta.size, 1)), means], axis=1)
    estimate = predictive_clt_variance(means)
    exact = tau**2 * sigma**2 / (sigma**2 + n * tau**2)
    assert np.median(estimate) == pytest.approx(exact, rel=0.03)
    inside = np.abs(theta - means[:, -1]) < 1.96 * np.sqrt(estimate)
    assert inside.mean() == pytest.approx(0.95, abs=0.015)
