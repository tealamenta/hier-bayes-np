import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hbnp import NormalNormal, normal_predictive  # noqa: E402
from hbnp.neural import (  # noqa: E402
    AGGREGATIONS,
    GaussianNeuralProcess,
    train,
)

MODEL = NormalNormal(mu=0.0, tau=1.0, sigma=1.0)


def build(aggregation, seed=0):
    torch.manual_seed(seed)
    return GaussianNeuralProcess(aggregation, dim=8, hidden=16)


def test_unknown_aggregation_is_rejected():
    with pytest.raises(ValueError):
        GaussianNeuralProcess("median")


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_predictive_has_one_positive_variance_per_group(aggregation):
    context = np.random.default_rng(0).normal(size=(7, 4))
    guess = build(aggregation).predict(context)
    assert guess.mean.shape == (7,)
    assert guess.var.shape == (7,)
    assert np.all(guess.var > 0)


def test_empty_context_is_rejected():
    with pytest.raises(ValueError):
        build("mean")(torch.zeros(3, 0))


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_predictive_ignores_the_order_of_the_context(aggregation):
    rng = np.random.default_rng(1)
    context = rng.normal(size=(5, 6))
    network = build(aggregation)
    first = network.predict(context)
    second = network.predict(context[:, rng.permutation(6)])
    np.testing.assert_allclose(first.mean, second.mean, atol=1e-5)
    np.testing.assert_allclose(first.var, second.var, rtol=1e-5)


def test_mean_aggregation_cannot_see_a_duplicated_context():
    context = np.random.default_rng(2).normal(size=(5, 3))
    doubled = np.concatenate([context, context], axis=1)
    network = build("mean")
    once, twice = network.predict(context), network.predict(doubled)
    np.testing.assert_allclose(once.mean, twice.mean, atol=1e-5)
    np.testing.assert_allclose(once.var, twice.var, rtol=1e-5)
    exact_once = normal_predictive(0.0, 1.0, 1.0, context)
    exact_twice = normal_predictive(0.0, 1.0, 1.0, doubled)
    assert np.all(exact_twice.var < exact_once.var - 0.05)


@pytest.mark.parametrize("aggregation", ["sum", "mean_size"])
def test_other_aggregations_see_a_duplicated_context(aggregation):
    context = np.random.default_rng(3).normal(size=(5, 3))
    doubled = np.concatenate([context, context], axis=1)
    network = build(aggregation)
    once, twice = network.predict(context), network.predict(doubled)
    assert np.max(np.abs(once.var - twice.var)) > 1e-4


def test_training_lowers_the_loss():
    network = build("mean_size")
    history = train(network, MODEL, [1, 2, 4], steps=300, seed=0, batch=64)
    assert len(history) == 300
    assert np.mean(history[-50:]) < np.mean(history[:50])


def test_training_is_reproducible():
    losses = []
    for _ in range(2):
        network = build("sum", seed=5)
        losses.append(train(network, MODEL, [2, 3], steps=20, seed=9))
    assert losses[0] == losses[1]


@pytest.mark.parametrize("sizes, steps", [([], 10), ([0, 2], 10), ([2], 0)])
def test_training_rejects_invalid_settings(sizes, steps):
    with pytest.raises(ValueError):
        train(build("mean"), MODEL, sizes, steps=steps, seed=0)
