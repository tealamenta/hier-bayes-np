import numpy as np
import pytest

from hbnp import NormalNormal


def test_shapes_and_reproducibility():
    model = NormalNormal(mu=1.0, tau=2.0, sigma=0.5)
    theta, y = model.sample_groups(7, 3, np.random.default_rng(0))
    theta2, y2 = model.sample_groups(7, 3, np.random.default_rng(0))
    assert theta.shape == (7,) and y.shape == (7, 3)
    np.testing.assert_array_equal(theta, theta2)
    np.testing.assert_array_equal(y, y2)


def test_moments_match_the_model():
    model = NormalNormal(mu=1.0, tau=2.0, sigma=0.5)
    theta, y = model.sample_groups(200_000, 2, np.random.default_rng(1))
    assert abs(theta.mean() - 1.0) < 0.02
    assert abs(theta.var() - 4.0) < 0.05
    assert abs((y - theta[:, None]).var() - 0.25) < 0.01
    # Two points of the same group share the group mean.
    assert abs(np.cov(y[:, 0], y[:, 1])[0, 1] - 4.0) < 0.06


def test_zero_observations_is_allowed():
    _, y = NormalNormal().sample_groups(4, 0, np.random.default_rng(2))
    assert y.shape == (4, 0)


@pytest.mark.parametrize(
    "kwargs", [{"tau": -1.0}, {"sigma": 0.0}, {"sigma": -2.0}]
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        NormalNormal(**kwargs)


def test_invalid_sizes():
    with pytest.raises(ValueError):
        NormalNormal().sample_groups(0, 3, np.random.default_rng(0))
