"""A conditional neural process for the Gaussian two-level model.

The network follows the construction of Garnelo et al. (2018): an
encoder maps every context observation to a vector, the vectors are
aggregated into one summary of the group, and a decoder turns the
summary into a predictive distribution, here a Gaussian for the next
observation of the group. There is no input variable ``x`` because a
group is described by its observations alone.

Three aggregations are available:

* ``"mean"``, the standard choice, which averages the encodings;
* ``"sum"``, which adds them, so the summary can carry the size;
* ``"mean_size"``, the average with the context size appended.

The average is unchanged when the context is duplicated, whereas the
exact predictive variance of the model depends on the context size
only. The experiment built on this module measures what that costs.

This module needs PyTorch (``pip install hbnp[neural]``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from hbnp.exact import GaussianPredictive
from hbnp.models import NormalNormal

AGGREGATIONS = ("mean", "sum", "mean_size")


def _mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_out),
    )


class GaussianNeuralProcess(nn.Module):
    """Conditional neural process with a Gaussian predictive.

    Parameters
    ----------
    aggregation : {"mean", "sum", "mean_size"}
        How the encodings of the context observations are combined.
    dim : int
        Dimension of the summary of a group.
    hidden : int
        Width of the two hidden layers of the encoder and the decoder.
    """

    def __init__(
        self, aggregation: str = "mean", dim: int = 16, hidden: int = 64
    ):
        super().__init__()
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
        self.aggregation = aggregation
        self.encoder = _mlp(1, hidden, dim)
        extra = 1 if aggregation == "mean_size" else 0
        self.decoder = _mlp(dim + extra, hidden, 2)

    def summary(self, context: torch.Tensor) -> torch.Tensor:
        """Return the summary of each group.

        Parameters
        ----------
        context : Tensor of shape (batch, n)
            Observations of ``batch`` groups, ``n >= 1`` each.

        Returns
        -------
        Tensor of shape (batch, dim) or (batch, dim + 1)
            Aggregated encodings, with ``log(n)`` appended for the
            ``"mean_size"`` aggregation.
        """
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape (batch, n >= 1)")
        codes = self.encoder(context.unsqueeze(-1))
        if self.aggregation == "sum":
            return codes.sum(dim=1)
        pooled = codes.mean(dim=1)
        if self.aggregation == "mean":
            return pooled
        size = torch.full(
            (context.shape[0], 1),
            float(np.log(context.shape[1])),
            dtype=context.dtype,
        )
        return torch.cat([pooled, size], dim=1)

    def forward(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the predictive mean and variance for each group.

        Parameters
        ----------
        context : Tensor of shape (batch, n)
            Observations of ``batch`` groups, ``n >= 1`` each.

        Returns
        -------
        mean, var : Tensor of shape (batch,)
            Parameters of the Gaussian predictive of the next
            observation of each group; ``var`` is positive.
        """
        out = self.decoder(self.summary(context))
        return out[:, 0], torch.exp(out[:, 1])

    def predict(self, context: np.ndarray) -> GaussianPredictive:
        """Evaluate the network on NumPy contexts, without gradients.

        Parameters
        ----------
        context : ndarray of shape (batch, n)
            Observations of ``batch`` groups, ``n >= 1`` each.

        Returns
        -------
        GaussianPredictive
            Predictive mean and variance, as float64 arrays.
        """
        tensor = torch.as_tensor(np.asarray(context), dtype=torch.float32)
        self.eval()
        with torch.no_grad():
            mean, var = self(tensor)
        return GaussianPredictive(
            mean=mean.double().numpy(), var=var.double().numpy()
        )


def train(
    network: GaussianNeuralProcess,
    model: NormalNormal,
    context_sizes: Sequence[int],
    steps: int,
    seed: int,
    batch: int = 256,
    lr: float = 1e-3,
) -> list[float]:
    """Train the network on fresh groups drawn from the model.

    Every step draws ``batch`` new groups, so the number of training
    groups is ``steps * batch`` and no group is seen twice: what is
    left of the error after training is not due to a small sample of
    groups. Within a step all groups share one context size, drawn
    uniformly from ``context_sizes``. The loss is the Gaussian negative
    log-likelihood of one further observation of each group, and the
    learning rate decays to zero along a cosine.

    Parameters
    ----------
    network : GaussianNeuralProcess
        Network to train, modified in place.
    model : NormalNormal
        Model the groups are drawn from.
    context_sizes : sequence of int
        Context sizes used in training, each at least 1.
    steps : int
        Number of gradient steps.
    seed : int
        Seed of the data stream. The initial weights depend on the
        global PyTorch seed, set by the caller before building the
        network.
    batch : int
        Groups per step.
    lr : float
        Initial learning rate of Adam.

    Returns
    -------
    list of float
        Training loss at each step, in nats.
    """
    sizes = [int(n) for n in context_sizes]
    if not sizes or min(sizes) < 1:
        raise ValueError("context sizes must be at least 1")
    if steps < 1 or batch < 1:
        raise ValueError("steps and batch must be positive")
    stream = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.Adam(network.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    history = []
    network.train()
    for _ in range(steps):
        pick = int(torch.randint(len(sizes), (1,), generator=stream))
        n = sizes[pick]
        theta = model.mu + model.tau * torch.randn(batch, 1, generator=stream)
        draws = torch.randn(batch, n + 1, generator=stream)
        y = theta + model.sigma * draws
        mean, var = network(y[:, :n])
        target = y[:, n]
        loss = (
            0.5
            * (
                torch.log(2 * torch.pi * var) + (target - mean) ** 2 / var
            ).mean()
        )
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        history.append(loss.item())
    return history
