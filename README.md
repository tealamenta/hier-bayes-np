# hbnp

Simulation study of neural processes against exact hierarchical Bayes
references.

Many data sets come as related groups: patients of several hospitals,
clients of a federated system, a collection of similar tasks. A
hierarchical model gives each group its own distribution and draws these
distributions from a common one. Neural processes learn that common
distribution with a neural network. They often predict well, but little
is known about when they match the Bayesian answer and when they fail.

This repository studies that question on simulated models where the
exact Bayesian answer can be computed, so that every error of a learned
predictor can be measured against a known reference.

## Status

| Step | Content | State |
| --- | --- | --- |
| 1 | Gaussian two-level model, exact references, error measures | done |
| 2 | A neural process on the Gaussian model: does it recover the context size? | done |
| 3 | One observation per group: regret and its plateau | to do |
| 4 | Common distribution with atoms; functions drawn from a Gaussian process | to do |
| 5 | Further failure experiments: few training groups, small summary, shifted common distribution | to do |

Steps 1 and 2 are implemented. Both use one model and one parameter
setting, and the network of step 2 is trained on an unlimited supply of
groups.

## The Gaussian two-level model

Each group `j` has a mean `theta_j ~ N(mu, tau^2)` and observations
`y_ij ~ N(theta_j, sigma^2)`. A new group brings `n_new` observations
(its context) and the task is to predict its next observation.

Two predictors are available in closed form:

- the **oracle** knows `mu` and `tau`; averaged over groups and contexts
  it is the best possible predictor under logarithmic loss;
- the **empirical Bayes plug-in** estimates `mu` and `tau^2` from `m`
  training groups of `n` observations (method of moments, `sigma`
  known) and applies the oracle formula.

Two errors are kept apart:

- the **context error**, the error of the oracle itself because the
  context is finite; it equals `0.5 * log(1 + v / sigma^2)` with `v` the
  posterior variance of the group mean, and no method can go below it;
- the **regret**, the excess logarithmic loss of a predictor over the
  oracle, equal on average to `KL(oracle || predictor)`.

## First result: the regret of empirical Bayes falls as 1/m

![Regret of the empirical Bayes predictor](figures/eb_regret.png)

*Regret against the oracle as a function of the number of training
groups `m`, for 1, 5 and 20 observations per training group. Each curve
is one context size of the new group (0, 1, 5 or 20 observations). The
grey band is a second-order expansion valid for large `m` and no
context. `mu = 0`, `tau = sigma = 1`; 20,000 independent replications
per point; standard errors are smaller than the markers.*

With `tau = sigma = 1`:

- **The regret decreases roughly as `1/m`.** Between `m = 200` and
  `m = 1000` the product `m * regret` changes by less than 3 % without
  context and by less than 20 % in every other configuration. The
  largest drift is for one observation per group and long contexts,
  where the product is still decreasing slowly.
- **The expansion matches the simulation without context.** At
  `m = 1000` the simulated regret is 0.001018, 0.000472 and 0.000398 for
  `n` = 1, 5 and 20 (standard errors below 0.00001), against 0.001000,
  0.000480 and 0.000400 for the expansion.
- **The regret is small next to the context error.** At `m = 1000` and a
  context of 5 observations the regret is at most 0.00011, while the
  context error is 0.077: once a thousand groups have been seen, almost
  all the remaining error comes from the short context, not from the
  estimation of the common distribution.
- **With very few groups a longer context does not help.** With `m = 2`
  groups of one observation, the estimated between-group variance is 0
  in 52 % of the replications; the plug-in then ignores the context, and
  its regret is 0.520 (s.e. 0.008) with 20 context observations against
  0.487 (s.e. 0.004) with none.

The expansion is a short computation of this project, not a published
result: see the docstring of `plugin_regret_no_context`. It ignores the
truncation of the variance estimate at 0 and is not accurate for small
`m`.

## Second result: a neural process that averages its context misjudges its own uncertainty

In this model the exact predictive variance depends on the number of
context observations only, not on their values. A neural process as in
Garnelo et al. (2018) encodes each observation, averages the encodings
and decodes the average. The average is unchanged when a context is
repeated twice, so it does not carry the context size directly. The
experiment asks what this costs.

A conditional neural process (Gaussian predictive, no latent variable)
is trained with context sizes drawn uniformly from 1 to 20 and three
ways of combining the encodings: the **mean**, the **sum**, and the
**mean with the context size appended**. Every training step draws new
groups, so the remaining error is not due to a small number of groups.

![Regret of the neural process by context size](figures/np_context_size.png)

*Left: regret against the exact predictive as a function of the context
size of the new group; thin lines are the 5 training seeds, thick lines
their average. The grey area marks the sizes seen in training. Right:
median predictive variance announced by the network. 20,000 training
steps of 256 groups; 20,000 test groups per point; `mu = 0`,
`tau = sigma = 1`.*

- **The mean aggregation announces a variance that barely moves with
  the context size.** From 5 to 100 observations it goes from 1.12 to
  1.09, while the exact value goes from 1.17 to 1.01. The network is
  under-confident for long contexts and over-confident for short ones
  (1.38 against 1.50 with one observation).
- **Its regret is 35 to 200 times that of the same network given the
  size.** Inside the training range the regret is 0.0018 to 0.028 for
  the mean, against 0.00005 to 0.00014 for the mean with the size
  appended. The control shows this is not a lack of capacity: trained on
  contexts of 5 observations only, the mean aggregation reaches a regret
  of 0.00001 at that size.
- **The network is not fully blind to the size.** The best predictor
  that uses the context average with a fixed weight and a fixed variance
  has a regret of 0.124 with one observation (see `size_blind_regret`);
  the network reaches 0.028. It picks up a cue from the spread of the
  context: a single observation has no spread at all.
- **Longer training sharpens that cue for one observation, not for
  two.** With four times more steps (3 seeds) the regret falls from
  0.028 to 0.0035 with one observation, stays at 0.015 with two and
  0.0085 with three, and is roughly halved from 10 observations on. It
  remains 17 to 110 times above the mean with the size appended.
- **The sum works inside the training range and breaks outside.** Its
  regret is about 0.0002 up to 20 observations, 0.031 at 40 and 0.71 at
  100, because the summary leaves the range seen in training. The mean
  with the size appended degrades far less (0.001 at 100).
- **Next to the context error, the cost is modest for short contexts and
  dominant for long ones.** The regret of the mean aggregation is about
  13 % of the context error with 1 or 20 observations, and exceeds it at
  100 (0.0056 against 0.0049).

Three cautions. The claim that the average hides the size is an
argument of this project, not a published theorem, and it is not strict:
under the model all observations are distinct, so the size could in
principle be read off the summary; the experiment shows the network
only learns part of it in the training time used. The network is the
conditional variant; the latent variant of Garnelo et al. is not tested.
And variants exist that aggregate by a sum of precisions (Volpp et al.,
2021, used by Rochussen and Fortuin, 2026), which this argument does not
concern.

## A measure borrowed from Fortini et al. (2026)

`predictive_clt_variance` computes the epistemic variance of a predictor
from its successive predictions alone, following the predictive central
limit theorem of Fortini et al. (2026). Applied to the exact predictive
of the Gaussian model, the resulting 95 % interval covers the true group
mean in 92.1 % of 20,000 replications with 20 observations, 94.4 % with
100 and 95.0 % with 500 (`scripts/check_predictive_clt.py`). The theorem is stated for bounded observations
and a distribution function; its use for a Gaussian mean is an
extrapolation checked by this simulation only. It has not yet been
applied to the neural process.

## Limits

- One model, one parameter setting (`tau = sigma = 1`).
- `sigma` is assumed known.
- The plug-in is a method-of-moments estimate, not a full hierarchical
  posterior with a prior on `(mu, tau)`.
- One small architecture (summary of dimension 16, two hidden layers of
  64 units), one optimiser setting, 20,000 or 80,000 steps. A negative
  result holds for that configuration.
- The neural process sees an unlimited number of training groups; the
  effect of few groups is not studied yet.

## Reproduce

```bash
pip install -e ".[experiments,neural,dev]"
pytest
python scripts/run_eb_regret.py         # about 1 minute, writes results/eb_regret.csv
python scripts/plot_eb_regret.py        # writes figures/eb_regret.png
python scripts/run_np_context_size.py   # about 20 minutes on 2 cores, writes results/np_context_size.csv
python scripts/plot_np_context_size.py  # writes figures/np_context_size.png
python scripts/check_predictive_clt.py  # prints the coverage table
```

Seeds are fixed, so the CSV files are reproduced exactly on the same
machine and library versions (checked by rerunning two of the training
runs with PyTorch 2.15 on CPU, one thread per run).

## Layout

```
src/hbnp/models.py     simulated hierarchical models
src/hbnp/exact.py      exact predictive laws and the empirical Bayes fit
src/hbnp/metrics.py    divergences, logarithmic loss, coverage, predictive-CLT variance
src/hbnp/neural.py     conditional neural process and its training loop (needs PyTorch)
scripts/               one script per experiment
tests/                 unit tests of the references and of the scripts
results/, figures/     outputs of the scripts
```

## References

- Garnelo M. et al. (2018). Neural Processes. arXiv:1807.01622.
- Nguyen X. (2016). Borrowing strengh in hierarchical Bayes: posterior
  concentration of the Dirichlet base measure. Bernoulli 22(3),
  1535-1571.
- Rousseau J., Szabó B. (2017). Asymptotic behaviour of the empirical
  Bayes posteriors associated to maximum marginal likelihood estimator.
  The Annals of Statistics 45(2), 833-865.
- Lucas J. et al. (2020). Theoretical bounds on estimation error for
  meta-learning. arXiv:2010.07140.
- Fortini S., Ng K., Petrone S., Rousseau J., Wei S. (2026). Uncertainty
  decomposition for Bayes-filtered transformers via Bayesian predictive
  inference. arXiv:2602.04596.
- Rochussen T., Fortuin V. (2026). Amortising inference and
  meta-learning priors in neural networks. arXiv:2602.08782.
- Volpp M. et al. (2021). Bayesian context aggregation for neural
  processes. ICLR 2021.
- Cannella N. et al. (2026). Universal priors: solving empirical Bayes
  via Bayesian inference and pretraining. arXiv:2602.15136.

## License

MIT.
