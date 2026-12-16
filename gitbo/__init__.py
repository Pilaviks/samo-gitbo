"""Safety-Aware Multi-Objective GIT-BO (SAMO-GIT-BO).

Constrained, multi-objective Bayesian optimisation with a frozen tabular-foundation-model
surrogate, evaluated on insulin protocol optimisation in the simglucose T1D simulator.

The full technical specification is `docs/SPEC.md`; it is the source of truth. Every module in
this package carries its owning contract from SPEC §5 in its own docstring, so that no file has
to be read alongside another to be understood.

The problem, in one block (SPEC §1)::

    x in [0,1]^32   ->  24 hourly basal multipliers, 4 carb ratios, 4 correction factors
                        each spanning 0.5x to 1.5x of that patient's own defaults

    f1 = time in range,            fraction of readings in [70, 180] mg/dL   MAXIMISE
    f2 = coefficient of variation, std(glucose) / mean(glucose)              MINIMISE
    c  = time below range,         fraction of readings under 70 mg/dL       c <= tau

    tau = 0.04

Fixed constants (SPEC §6, `log/decisions.md`) — changing any of these costs an amendment entry
in `log/amendments.md`::

    beta = 2.33     UCB exploration, as published in GIT-BO
    r    = 10       subspace dimension, fixed; the adaptive rule is a variant, not the default
    tau  = 0.04     2019 international consensus on CGM metrics
    rho  = 0.05     augmented Chebyshev
    delta           OPEN. Set explicitly on 30 Sep, reported, never tuned
"""
