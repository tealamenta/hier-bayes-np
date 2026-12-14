import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hbnp import NormalNormal, normal_predictive  # noqa: E402
from hbnp.neural import (  # noqa: E402
    AGGREGATIONS,
    GaussianNeuralProcess,
    train,
    train_on_groups,
    validation_loss,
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


def sample(m, n, seed):
    return MODEL.sample_groups(m, n, np.random.default_rng(seed))[1]


def test_training_on_groups_keeps_the_best_held_out_weights():
    network = build("mean_size")
    held_out = sample(40, 6, 1)
    report = train_on_groups(
        network,
        sample(30, 6, 0),
        steps=200,
        seed=0,
        validation=held_out,
        check_every=20,
        batch=32,
    )
    steps = [step for step, _ in report["checks"]]
    values = [value for _, value in report["checks"]]
    assert steps == list(range(20, 201, 20))
    assert report["best_step"] == steps[int(np.argmin(values))]
    kept = validation_loss(network, torch.as_tensor(held_out).float())
    assert kept == pytest.approx(min(values), rel=1e-6)
    assert len(report["losses"]) == 200


def test_training_on_groups_without_validation_keeps_the_last_weights():
    network = build("mean")
    report = train_on_groups(network, sample(20, 4, 2), steps=30, seed=1)
    assert report["checks"] == []
    assert report["best_step"] == 30
    for name, weight in network.state_dict().items():
        assert torch.equal(weight, report["last_state"][name])


def test_training_on_groups_is_reproducible():
    losses = []
    for _ in range(2):
        network = build("sum", seed=3)
        report = train_on_groups(network, sample(15, 5, 4), steps=25, seed=2)
        losses.append(report["losses"])
    assert losses[0] == losses[1]


@pytest.mark.parametrize(
    "shape, steps", [((5, 1), 10), ((0, 4), 10), ((5, 4), 0)]
)
def test_training_on_groups_rejects_invalid_settings(shape, steps):
    with pytest.raises(ValueError):
        train_on_groups(build("mean"), np.zeros(shape), steps=steps, seed=0)


def test_validation_loss_needs_two_observations_per_group():
    with pytest.raises(ValueError):
        validation_loss(build("mean"), torch.zeros(4, 1))
