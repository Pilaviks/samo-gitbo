from dataclasses import replace

import numpy as np
import pytest

from gitbo import harness, optimize, run
from gitbo.problem import initial_design
from gitbo.subspace import N_CANDIDATES, SCALE


def test_every_method_has_an_s1_variant_that_differs_only_in_scale():
    assert SCALE == 0.2
    base = [m for m in optimize.METHODS if not m.endswith("-s1")]
    assert len(base) == 5 and set(run.GITBO_METHODS) == set(optimize.METHODS)
    for m in base:
        assert optimize.METHODS[m].scale == 0.2
        assert optimize.METHODS[f"{m}-s1"] == replace(optimize.METHODS[m], scale=1.0)


@pytest.mark.parametrize("method,s", [("samo-gitbo", 0.2), ("samo-gitbo-v1-perobj", 0.2), ("gitbo-scalarized", 0.2),
                                      ("samo-gitbo-s1", 1.0), ("samo-gitbo-v1-perobj-s1", 1.0)])
def test_candidates_are_the_pre_amendment_7_formula_at_the_methods_scale(method, s, monkeypatch):
    """Given the subspace, candidates are exactly clip(centroid + V z, 0, 1), z ~ U([-s, s]^r), drawn
    from default_rng(seed) in order: for s = 0.2 the scheme as it ran before Amendment 7."""
    seen = []
    real = optimize.generate_candidates

    def spy(V, x_ref, m, s, rng, log):
        Xc = real(V, x_ref, m=m, s=s, rng=rng, log=log)
        seen.append((V, x_ref, m, s, Xc))
        return Xc

    monkeypatch.setattr(optimize, "generate_candidates", spy)
    D, seed = 30, 1234
    X = initial_design(12, D, 0, harness.anchor_point(D))
    Y = harness.c2dtlz2_evaluate(X, D)
    optimize.propose(X, Y, optimize.METHODS[method], seed, harness.anchor_point(D))
    rng, x_ref = np.random.default_rng(seed), X.mean(axis=0)
    assert len(seen) == (2 if "perobj" in method else 1)
    for V, xr, m, s_used, Xc in seen:  # per-objective: two calls drawing from one generator, in order
        assert s_used == s and m == N_CANDIDATES // len(seen)
        np.testing.assert_array_equal(xr, x_ref)
        Z = rng.uniform(-s, s, size=(m, V.shape[1]))  # the formula, written out independently
        np.testing.assert_array_equal(Xc, np.clip(x_ref + Z @ V.T, 0.0, 1.0))
