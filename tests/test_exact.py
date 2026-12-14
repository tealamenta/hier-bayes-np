import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from hbnp import (
    NormalNormal,
    empirical_bayes_fit,
    gaussian_kl,
    normal_predictive,
    plugin_regret_no_context,
    size_blind_regret,
)


def brute_force_predictive(mu, tau, sigma, context, grid):
    """Predictive density by numerical integration over the group mean."""
    theta = np.linspace(mu - 12 * tau, mu + 12 * tau, 20001)
    log_post = norm.logpdf(theta, mu, tau)
    for value in context:
        log_post = log_post + norm.logpdf(value, theta, sigma)
    post = np.exp(log_post - log_post.max())
    post /= integrate.trapezoid(post, theta)
    dens = norm.pdf(grid[:, None], theta[None, :], sigma) * post[None, :]
    return integrate.trapezoid(dens, theta, axis=1)


@pytest.mark.parametrize("n_new", [0, 1, 4])
def test_oracle_matches_numerical_integration(n_new):
    mu, tau, sigma = 0.7, 1.3, 0.8
    context = np.random.default_rng(3).normal(1.5, sigma, size=n_new)
    pred = normal_predictive(mu, tau**2, sigma, context)
    grid = np.linspace(-6.0, 8.0, 9)
    expected = brute_force_predictive(mu, tau, sigma, context, grid)
    got = norm.pdf(grid, pred.mean, np.sqrt(pred.var))
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-12)


def test_no_context_gives_the_marginal_law():
    pred = normal_predictive(2.0, 9.0, 4.0, np.empty(0))
    assert pred.mean == pytest.approx(2.0)
    assert pred.var == pytest.approx(9.0 + 16.0)


def test_long_context_recovers_the_group():
    rng = np.random.default_rng(4)
    context = rng.normal(3.0, 1.0, size=200_000)
    pred = normal_predictive(0.0, 1.0, 1.0, context)
    assert pred.mean == pytest.approx(3.0, abs=0.01)
    assert pred.var == pytest.approx(1.0, abs=1e-4)


def test_zero_between_group_variance_ignores_the_context():
    pred = normal_predictive(1.0, 0.0, 2.0, np.array([10.0, 12.0]))
    assert pred.mean == pytest.approx(1.0)
    assert pred.var == pytest.approx(4.0)


def test_broadcasting_over_replications():
    context = np.zeros((5, 3))
    pred = normal_predictive(np.arange(5.0), np.ones(5), 1.0, context)
    assert pred.mean.shape == (5,) and pred.var.shape == (5,)
    np.testing.assert_allclose(pred.mean, np.arange(5.0) / 4.0)


def test_empirical_bayes_is_consistent():
    model = NormalNormal(mu=-1.0, tau=1.5, sigma=2.0)
    _, y = model.sample_groups(100_000, 3, np.random.default_rng(5))
    mu_hat, tau2_hat = empirical_bayes_fit(y, model.sigma)
    assert mu_hat == pytest.approx(-1.0, abs=0.02)
    assert tau2_hat == pytest.approx(2.25, abs=0.05)


def test_empirical_bayes_truncates_at_zero():
    # Identical group means: the moment estimate would be negative.
    y = np.tile(np.array([[-1.0, 1.0]]), (6, 1))
    mu_hat, tau2_hat = empirical_bayes_fit(y, 1.0)
    assert mu_hat == pytest.approx(0.0)
    assert tau2_hat == 0.0


def test_empirical_bayes_handles_replications():
    y = np.random.default_rng(6).normal(size=(11, 8, 2))
    mu_hat, tau2_hat = empirical_bayes_fit(y, 1.0)
    assert mu_hat.shape == (11,) and tau2_hat.shape == (11,)
    assert np.all(tau2_hat >= 0)


@pytest.mark.parametrize("shape", [(1, 3), (4, 0), (5,)])
def test_empirical_bayes_rejects_bad_shapes(shape):
    with pytest.raises(ValueError):
        empirical_bayes_fit(np.zeros(shape), 1.0)


def test_predictive_rejects_bad_parameters():
    with pytest.raises(ValueError):
        normal_predictive(0.0, -1.0, 1.0, np.zeros(2))
    with pytest.raises(ValueError):
        normal_predictive(0.0, 1.0, 0.0, np.zeros(2))


@pytest.mark.parametrize("n", [1, 5])
def test_regret_expansion_against_simulation(n):
    model = NormalNormal(mu=0.3, tau=1.0, sigma=1.0)
    m, reps = 400, 40_000
    rng = np.random.default_rng(9)
    theta = model.mu + model.tau * rng.standard_normal((reps, m))
    y = theta[:, :, None] + model.sigma * rng.standard_normal((reps, m, n))
    mu_hat, tau2_hat = empirical_bayes_fit(y, model.sigma)
    total = model.tau**2 + model.sigma**2
    kl = gaussian_kl(model.mu, total, mu_hat, tau2_hat + model.sigma**2)
    expected = plugin_regret_no_context(model.tau, model.sigma, n, m)
    assert kl.mean() == pytest.approx(expected, rel=0.05)


def test_regret_expansion_rejects_bad_arguments():
    with pytest.raises(ValueError):
        plugin_regret_no_context(1.0, 1.0, 0, 10)
    with pytest.raises(ValueError):
        plugin_regret_no_context(1.0, 1.0, 3, 1)


def test_size_blind_regret_is_zero_for_a_single_size():
    assert size_blind_regret(1.0, 1.0, [5], 5) == pytest.approx(0.0)


def test_size_blind_regret_is_positive_for_mixed_sizes():
    values = [size_blind_regret(1.0, 1.0, range(1, 21), n) for n in (1, 20)]
    assert min(values) > 1e-3


def test_size_blind_regret_matches_simulation():
    tau, sigma, sizes, n = 1.3, 0.8, range(1, 11), 2
    rng = np.random.default_rng(11)
    _, context = NormalNormal(0.0, tau, sigma).sample_groups(200_000, n, rng)
    exact = normal_predictive(0.0, tau**2, sigma, context)
    slope = tau**2 / (tau**2 + sigma**2 * np.mean(1 / np.arange(1, 11)))
    var = tau**2 + sigma**2 - slope * tau**2
    blind_mean = slope * context.mean(axis=1)
    kl = gaussian_kl(exact.mean, exact.var, blind_mean, var)
    assert size_blind_regret(tau, sigma, sizes, n) == pytest.approx(
        kl.mean(), rel=0.02
    )


@pytest.mark.parametrize(
    "tau, sizes, n",
    [(0.0, [1], 1), (1.0, [], 1), (1.0, [0], 1), (1.0, [1], 0)],
)
def test_size_blind_regret_rejects_invalid_arguments(tau, sizes, n):
    with pytest.raises(ValueError):
        size_blind_regret(tau, 1.0, sizes, n)
