"""Tests of the BaBar 2010 D0 -> KS K+ K- model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from particle.particle import literals as lp
from tensorwaves.data.rng import NumpyUniformRNG
from tensorwaves.function.sympy import create_parametrized_function

from aman_examples.d02kskk import (
    COMPONENTS,
    FIT_FRACTIONS,
    REFERENCE,
    equal_phase_bins,
    formulate_model,
)
from aman_examples.phasespace import DalitzPlotGenerator

VARIABLES = ("m2_kskm", "m2_kskp")

#: Fractions (%) of D0 -> KS K+ K- in CLEO's equal-Delta-delta_D bins predicted by the
#: BaBar 2010 model: CLEO, PRD 82, 112006, Table VI, as (F_i, error, F_-i, error).
CLEO_PREDICTED = {
    2: [(22.5, 4.2, 28.6, 1.1), (21.1, 1.2, 27.8, 4.1)],
    3: [(19.8, 3.8, 25.6, 1.0), (22.7, 1.4, 26.1, 5.3), (1.4, 0.7, 3.8, 1.6)],
    4: [
        (18.3, 3.3, 23.0, 1.1),
        (8.5, 1.0, 8.6, 1.3),
        (16.3, 1.3, 21.3, 4.0),
        (0.5, 0.4, 3.5, 1.3),
    ],
}


def _load_reference():
    path = Path(__file__).parent / "d02kskk_reference.py"
    spec = importlib.util.spec_from_file_location("d02kskk_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _load_reference()


@pytest.fixture(scope="module")
def model():
    return formulate_model()


@pytest.fixture(scope="module")
def masses(model):
    p = model.parameter_defaults
    return tuple(p[model.masses[k]] for k in ("K", "KS", "K", "D"))


@pytest.fixture(scope="module")
def phsp(masses):
    generator = DalitzPlotGenerator(masses, variables=VARIABLES)
    return generator.generate(1_000_000, NumpyUniformRNG(seed=0))


@pytest.fixture(scope="module")
def amplitude(model):
    return create_parametrized_function(
        model.amplitude.doit(), model.parameter_defaults, backend="numpy"
    )


def test_couplings(model):
    assert set(model.components) == set(COMPONENTS)
    free = model.free_couplings()
    assert REFERENCE not in free
    assert set(free) == set(COMPONENTS) - {REFERENCE}
    assert model.parameter_defaults[model.couplings[REFERENCE]] == 1


def test_amplitude_matches_reference(masses, phsp, amplitude):
    sample = {k: v[:50_000] for k, v in phsp.items()}
    values = amplitude(sample)
    m_k, m_ks, _, m_d = masses
    other = (lp.eta.mass / 1e3, lp.pi_0.mass / 1e3, lp.pi_plus.mass / 1e3)
    expected = reference.amplitude(
        sample["m2_kskp"], sample["m2_kskm"], (m_k, m_ks, m_d, *other)
    )
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, expected, rtol=1e-12)


def test_fit_fractions(model, phsp):
    """Fit fractions of PRL 105, 081803, Table II, to 1% (absolute)."""
    defaults = model.parameter_defaults
    intensity = create_parametrized_function(
        model.intensity.doit(), defaults, backend="numpy"
    )
    total = np.mean(intensity(phsp))
    fractions = {}
    for name in COMPONENTS:
        term = create_parametrized_function(
            sp.Abs(model.term(name)).doit() ** 2, defaults, backend="numpy"
        )
        fractions[name] = 100 * np.mean(term(phsp)) / total
    for name, expected in FIT_FRACTIONS.items():
        assert fractions[name] == pytest.approx(expected, abs=1.0), name
    assert sum(fractions.values()) == pytest.approx(163.4, abs=1.0)


@pytest.mark.parametrize("n_bins", [2, 3, 4])
def test_cleo_binned_fractions(amplitude, phsp, n_bins):
    """Fractions in CLEO's bins agree with the BaBar 2010 predictions within errors."""
    bins = equal_phase_bins(amplitude, phsp, n_bins)
    weights = np.abs(amplitude(phsp)) ** 2
    total = weights.sum()
    for i, (f_i, err_i, f_mi, err_mi) in enumerate(CLEO_PREDICTED[n_bins], start=1):
        assert 100 * weights[bins == i].sum() / total == pytest.approx(f_i, abs=err_i)
        assert 100 * weights[bins == -i].sum() / total == pytest.approx(
            f_mi, abs=err_mi
        )
