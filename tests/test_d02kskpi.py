"""Tests of the LHCb 2016 D0 -> KS K-+ pi+- models."""

from __future__ import annotations

import importlib.util
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from particle.particle import literals as lp
from tensorwaves.data.rng import NumpyUniformRNG
from tensorwaves.function.sympy import create_parametrized_function

from aman_examples.d02kskpi import (
    COUPLINGS,
    FIT_FRACTION_SUMS,
    FIT_FRACTIONS,
    MODES,
    REFERENCE,
    S_WAVES,
    components_of,
    formulate_model,
    lass_b,
)
from aman_examples.phasespace import DalitzPlotGenerator

VARIABLES = ("m2_kspi", "m2_kpi")
MODELS = [(mode, s_wave) for mode in MODES for s_wave in S_WAVES]

#: Coherence factors of LHCb, PRD 93, 052018, Table 9: R_KSKpi, R_K*K and
#: delta_KSKpi - delta_K*K (degrees).
COHERENCE = {"glass": (0.573, 0.831, 0.2), "lass": (0.571, 0.835, -0.0)}


def _load_reference():
    path = Path(__file__).parent / "d02kskpi_reference.py"
    spec = importlib.util.spec_from_file_location("d02kskpi_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _load_reference()


@cache
def _model(mode, s_wave):
    return formulate_model(mode, s_wave)


@cache
def _amplitude(mode, s_wave):
    model = _model(mode, s_wave)
    return create_parametrized_function(
        model.amplitude.doit(), model.parameter_defaults, backend="numpy"
    )


@pytest.fixture(scope="module")
def masses():
    model = _model("KS K- pi+", "glass")
    p = model.parameter_defaults
    return tuple(p[model.masses[k]] for k in ("KS", "pi", "K", "D"))


@pytest.fixture(scope="module")
def phsp(masses):
    generator = DalitzPlotGenerator(masses, variables=VARIABLES)
    return generator.generate(1_000_000, NumpyUniformRNG(seed=0))


@pytest.mark.parametrize(("mode", "s_wave"), MODELS)
def test_couplings(mode, s_wave):
    model = _model(mode, s_wave)
    assert tuple(model.components) == components_of(mode, s_wave)
    assert set(model.free_couplings()) == set(COUPLINGS[mode, s_wave]) - {REFERENCE}
    assert model.parameter_defaults[model.couplings[REFERENCE]] == 1
    assert set(FIT_FRACTIONS[mode, s_wave]) == set(model.components)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="mode"):
        formulate_model("KS pi+ pi-")
    with pytest.raises(ValueError, match="S-wave"):
        formulate_model(s_wave="kmatrix")


def test_lass_form_factor_coefficients():
    """b = U b' with U of Table 15 as printed."""
    assert lass_b("c") == pytest.approx((
        -0.460 * 60 + 0.702 * 4 - 0.543 * 3,
        0.776 * 60 + 0.197 * 4 - 0.631 * 3,
        -0.433 * 60 - 0.711 * 4 - 0.554 * 3,
    ))


@pytest.mark.parametrize(("mode", "s_wave"), MODELS)
def test_amplitude_matches_reference(mode, s_wave, masses, phsp):
    sample = {k: v[:50_000] for k, v in phsp.items()}
    values = _amplitude(mode, s_wave)(sample)
    expected = reference.amplitude(
        sample["m2_kspi"],
        sample["m2_kpi"],
        mode,
        s_wave,
        (*masses, lp.eta.mass / 1e3),
    )
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, expected, rtol=1e-10)


@pytest.mark.parametrize(("mode", "s_wave"), MODELS)
def test_fit_fractions(mode, s_wave, phsp):
    """Fit fractions of LHCb, PRD 93, 052018, Tables 5 and 6, to 1% (absolute)."""
    model = _model(mode, s_wave)
    defaults = model.parameter_defaults
    total = np.mean(np.abs(_amplitude(mode, s_wave)(phsp)) ** 2)
    fractions = {}
    for name in model.components:
        term = create_parametrized_function(
            sp.Abs(model.term(name)).doit() ** 2, defaults, backend="numpy"
        )
        fractions[name] = 100 * np.mean(term(phsp)) / total
    for name, expected in FIT_FRACTIONS[mode, s_wave].items():
        assert fractions[name] == pytest.approx(expected, abs=1.0), name
    expected_sum = FIT_FRACTION_SUMS[mode, s_wave]
    assert sum(fractions.values()) == pytest.approx(expected_sum, abs=1.5)


@pytest.mark.parametrize("s_wave", S_WAVES)
def test_coherence_factors(s_wave, phsp):
    """Coherence factors of LHCb, PRD 93, 052018, Table 9."""
    a_plus = _amplitude("KS K+ pi-", s_wave)(phsp)
    a_minus = _amplitude("KS K- pi+", s_wave)(phsp)
    m_kstar = _model("KS K- pi+", s_wave).parameter_defaults[
        sp.Symbol(R"m_{K^*(892)^\pm}", positive=True)
    ]

    def coherence(selection):
        z = np.sum(a_plus[selection] * np.conj(a_minus[selection]))
        norm = np.sqrt(
            np.sum(np.abs(a_plus[selection]) ** 2)
            * np.sum(np.abs(a_minus[selection]) ** 2)
        )
        return np.abs(z) / norm, np.degrees(np.angle(z))

    r_full, delta_full = coherence(np.ones(len(a_plus), dtype=bool))
    r_kstar, delta_kstar = coherence(np.abs(np.sqrt(phsp["m2_kspi"]) - m_kstar) < 0.1)
    expected_full, expected_kstar, expected_delta = COHERENCE[s_wave]
    assert r_full == pytest.approx(expected_full, abs=0.01)
    assert r_kstar == pytest.approx(expected_kstar, abs=0.01)
    assert delta_full - delta_kstar == pytest.approx(expected_delta, abs=2.0)
