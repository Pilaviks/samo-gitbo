import numpy as np
import pytest

from gitbo.encoding import DIM, block_of, decode, defaults, encode

PATIENTS = ("adult#001", "adult#002", "adult#003")


@pytest.mark.parametrize("patient", PATIENTS)
def test_half_is_exactly_the_defaults(patient):
    p, d = encode(np.full(DIM, 0.5), patient), defaults(patient)
    assert np.array_equal(p.basal, d.basal)
    assert np.array_equal(p.cr, d.cr)
    assert np.array_equal(p.cf, d.cf)


@pytest.mark.parametrize("patient", PATIENTS)
def test_defaults_match_bbcontroller(patient):
    from simglucose.controller.basal_bolus_ctrller import BBController

    bb = BBController()
    p = bb.patient_params[bb.patient_params.Name.str.match(patient)]
    q = bb.quest[bb.quest.Name.str.match(patient)]
    d = defaults(patient)
    assert np.all(d.basal == p.u2ss.values.item() * p.BW.values.item() / 6000)
    assert np.all(d.cr == q.CR.values.item())
    assert np.all(d.cf == q.CF.values.item())


@pytest.mark.parametrize("patient", PATIENTS)
def test_endpoints(patient):
    d = defaults(patient).as_vector()
    assert np.array_equal(encode(np.zeros(DIM), patient).as_vector(), 0.5 * d)
    assert np.array_equal(encode(np.ones(DIM), patient).as_vector(), 1.5 * d)


@pytest.mark.parametrize("patient", PATIENTS)
def test_outputs_inside_range_and_positive(patient):
    d = defaults(patient).as_vector()
    X = np.random.default_rng(0).random((100, DIM))
    for x in X:
        v = encode(x, patient).as_vector()
        assert np.all(v > 0)
        assert np.all((v >= 0.5 * d) & (v <= 1.5 * d))


@pytest.mark.parametrize("patient", PATIENTS)
def test_decode_inverts_encode(patient):
    x = np.random.default_rng(1).random(DIM)
    np.testing.assert_allclose(decode(encode(x, patient), patient), x, rtol=0, atol=1e-12)


def test_each_coordinate_moves_only_its_parameter():
    base = encode(np.full(DIM, 0.5), "adult#001").as_vector()
    for i in range(DIM):
        x = np.full(DIM, 0.5)
        x[i] = 1.0
        changed = np.flatnonzero(encode(x, "adult#001").as_vector() != base)
        assert changed.tolist() == [i]


def test_defaults_cannot_be_mutated_through_the_cache():
    d = defaults("adult#001")
    d.basal[:] = 0
    assert np.all(defaults("adult#001").basal > 0)


@pytest.mark.parametrize("bad", [np.full(31, 0.5), np.full(DIM, 1.01), np.full(DIM, -0.01)])
def test_rejects_bad_x(bad):
    with pytest.raises(ValueError):
        encode(bad, "adult#001")


def test_rejects_unknown_patient():
    with pytest.raises(ValueError):
        encode(np.full(DIM, 0.5), "adult#999")


def test_blocks():
    assert [block_of(h) for h in (0, 5, 6, 11, 12, 17, 18, 23)] == [0, 0, 1, 1, 2, 2, 3, 3]
