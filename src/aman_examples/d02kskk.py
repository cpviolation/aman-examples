r"""The BaBar 2010 :math:`D^0 \to K^0_S K^+ K^-` amplitude model.

The isobar model of the BaBar :math:`D^0`-mixing and :math:`\gamma` measurements of 2010
(PRL 105 (2010) 081803, arXiv:1004.5053, used in PRL 105 (2010) 121801,
arXiv:1005.1096), in the formalism of BaBar PRD 78 (2008) 034023 (arXiv:0804.2089). It
is a coherent sum of eight quasi-two-body terms:

- :math:`K^0_S a_0(980)^0`, :math:`K^0_S \phi(1020)`, :math:`K^0_S f_0(1370)`,
  :math:`K^0_S f_2(1270)`, :math:`K^0_S a_0(1450)^0` on :math:`m^2(K^+K^-)`;
- the Cabibbo-favoured :math:`K^- a_0(980)^+` and :math:`K^- a_0(1450)^+` on
  :math:`m^2(K^0_S K^+)`;
- the doubly-Cabibbo-suppressed :math:`K^+ a_0(980)^-` on :math:`m^2(K^0_S K^-)`.

Particles are labelled :math:`a = K^-`, :math:`b = K^0_S`, :math:`c = K^+`; the
kinematic variables are :math:`s_{ab} = m^2(K^0_S K^-)` (``m2_kskm``) and :math:`s_{bc}
= m^2(K^0_S K^+)` (``m2_kskp``), as in :mod:`.d02kspipi`.

The couplings (magnitude and phase in radians, :data:`COUPLINGS`), the
:math:`\phi(1020)` mass and width and the :math:`a_0(980)` coupling :math:`g_{K\bar K}`
are those of Table II of PRL 105, 081803. The lineshapes are relativistic Breit-Wigners
with mass-dependent widths and Blatt-Weisskopf form factors of radius
:math:`1.5\,\mathrm{GeV}^{-1}` at both vertices (:class:`.BelleBreitWigner`, the same
BaBar 2008 parametrisation as in :mod:`.d02kspipi`), and for the :math:`a_0(980)` the
coupled-channel Breit-Wigner :class:`.CoupledChannelBreitWigner`, with :math:`m_0 =
999\,\mathrm{MeV}` and :math:`g_{\eta\pi} = 324\,\mathrm{MeV}` (Crystal Barrel, PRD 57,
3860). Spin factors are Zemach tensors.

The papers leave some inputs open. They are fixed here by reproducing the fit fractions
of Table II of PRL 105, 081803 and the binned predictions of the BaBar 2010 model in
Table VI of CLEO, PRD 82, 112006 (arXiv:1010.2817), see ``tests/test_d02kskk.py``:

- the spin-1 Zemach factor of the :math:`\phi(1020)` is :math:`s_{ab} - s_{bc} =
  m^2(K^0_S K^-) - m^2(K^0_S K^+)`, i.e. :class:`.ZemachSpinFactor` with :math:`(A, B,
  C) = (K^-, K^+, K^0_S)`; with the opposite sign the fit fractions add up to 148%
  instead of 163%;
- :math:`a_0(1450)` and :math:`f_2(1270)` masses and widths from PDG 2006 (the edition
  BaBar cites), :math:`f_0(1370)` from E791 (PRL 86, 765), cited by BaBar;
- the phase-space factors :math:`\rho_{K\bar K}` use the masses of the actual decay
  products, :math:`\rho_{\eta\pi}` those of :math:`\eta\pi^0` or :math:`\eta\pi^\pm`;
- final-state masses are the current PDG values.

The fit fractions are then reproduced to about 1% (absolute); their sum is 163.7%
(163.4% in the paper). CLEO's equal-:math:`\Delta\delta_D` bins, built from this model,
contain the fractions of events predicted there when CLEO's :math:`m^2_\pm` are
identified with :math:`m^2(K^0_S K^\mp)` here; that is, CLEO's :math:`f_D` is the
:math:`\bar{D}^0` amplitude in the labelling of this module.
"""

from __future__ import annotations

import cmath
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp
from particle.particle import literals as lp

from aman_examples.d02kspipi import DalitzModel, ZemachSpinFactor
from aman_examples.dynamics import BelleBreitWigner, CoupledChannelBreitWigner

if TYPE_CHECKING:
    from collections.abc import Callable

    from tensorwaves.interface import DataSample

#: Couplings (magnitude, phase in radians) of PRL 105, 081803, Table II, in its order.
COUPLINGS = {
    "a0980zero": (1.0, 0.0),
    "phi1020": (0.2313, -0.977),
    "a01450plus": (0.93, 1.66),
    "a0980plus": (0.635, -2.91),
    "a01450zero": (0.83, -1.93),
    "f01370": (0.16, 0.2),
    "f21270": (0.385, 0.06),
    "a0980minus": (0.125, 2.47),
}
#: Components of the coherent sum.
COMPONENTS = tuple(COUPLINGS)
#: Reference component: coupling fixed to 1.
REFERENCE = "a0980zero"
#: Fit fractions (%) of PRL 105, 081803, Table II.
FIT_FRACTIONS = {
    "a0980zero": 51.8,
    "phi1020": 44.1,
    "a01450plus": 25.6,
    "a0980plus": 19.5,
    "a01450zero": 19.3,
    "f01370": 1.7,
    "f21270": 0.7,
    "a0980minus": 0.7,
}

#: Breit-Wigner masses and widths (GeV): phi(1020) from PRL 105, 081803; a0(1450),
#: f2(1270) from PDG 2006; f0(1370) from E791, PRL 86, 765.
RESONANCES = {
    "phi1020": (1.01955, 0.00460),
    "a01450": (1.474, 0.265),
    "f01370": (1.434, 0.173),
    "f21270": (1.2754, 0.1851),
}
#: a0(980) coupled-channel Breit-Wigner: m0, g_etapi (Crystal Barrel), g_KK (BaBar 2010), in GeV.
A0980 = {"m0": 0.999, "g_etapi": 0.324, "g_kk": 0.537}
#: Blatt-Weisskopf radius (GeV^-1) of the resonance and D vertices.
RADIUS = 1.5

LATEX = {
    "a0980zero": R"a_0(980)^0",
    "phi1020": R"\phi(1020)",
    "a01450plus": R"a_0(1450)^+",
    "a0980plus": R"a_0(980)^+",
    "a01450zero": R"a_0(1450)^0",
    "f01370": R"f_0(1370)",
    "f21270": R"f_2(1270)",
    "a0980minus": R"a_0(980)^-",
    "a01450": R"a_0(1450)",
}

#: Kinematic variables: m^2(KS K-) and m^2(KS K+), in GeV^2
m2_kskm, m2_kskp = sp.symbols("m2_kskm m2_kskp", positive=True)


def formulate_model(  # ruff: ignore[too-many-locals]
    final_state_masses: tuple[float, float, float] | None = None,
) -> DalitzModel:
    r"""Build the BaBar 2010 :math:`D^0 \to K^0_S K^+ K^-` model as SymPy expressions.

    Args:
        final_state_masses: :math:`(m_{K^\pm}, m_{K^0_S}, m_{D^0})` in GeV; PDG values
            by default.
    """
    if final_state_masses is None:
        final_state_masses = (
            lp.K_plus.mass / 1e3,
            lp.K_S_0.mass / 1e3,
            lp.D_0.mass / 1e3,
        )
    defaults: dict[sp.Symbol, Any] = {}

    def symbol(name: str, value: Any, **assumptions: bool) -> sp.Symbol:
        s = sp.Symbol(name, **assumptions)
        defaults[s] = value
        return s

    m_k = symbol(R"m_{K^\pm}", final_state_masses[0], positive=True)
    m_ks = symbol(R"m_{K^0_S}", final_state_masses[1], positive=True)
    m_d = symbol(R"m_{D^0}", final_state_masses[2], positive=True)
    m_eta = symbol(R"m_{\eta}", lp.eta.mass / 1e3, positive=True)
    m_pi0 = symbol(R"m_{\pi^0}", lp.pi_0.mass / 1e3, positive=True)
    m_pi = symbol(R"m_{\pi^\pm}", lp.pi_plus.mass / 1e3, positive=True)
    s_ab, s_bc = m2_kskm, m2_kskp
    s_ac = m_d**2 + m_ks**2 + 2 * m_k**2 - s_ab - s_bc
    d = symbol("d", RADIUS, positive=True)

    resonances = {
        key: (
            symbol(f"m_{{{LATEX[key]}}}", m0, positive=True),
            symbol(Rf"\Gamma_{{{LATEX[key]}}}", width, positive=True),
        )
        for key, (m0, width) in RESONANCES.items()
    }
    a0_m0 = symbol(R"m_{a_0(980)}", A0980["m0"], positive=True)
    a0_g_etapi = symbol(R"g_{\eta\pi}", A0980["g_etapi"], positive=True)
    a0_g_kk = symbol(R"g_{K\bar{K}}", A0980["g_kk"], positive=True)

    # (s, daughters (A, B), spectator C) of each pair
    pairs = {
        "ac": (s_ac, m_k, m_k, m_ks),  # K- K+
        "bc": (s_bc, m_ks, m_k, m_k),  # KS K+
        "ab": (s_ab, m_ks, m_k, m_k),  # KS K-
    }

    def bw(key: str, pair: str, j: int) -> sp.Expr:
        m0, gamma0 = resonances[key]
        s, ma, mb, mc = pairs[pair]
        return BelleBreitWigner(s, m0, gamma0, ma, mb, mc, m_d, m_d, d, d, L=j)

    def zemach_kk(j: int) -> sp.Expr:
        # (A, B, C) = (K-, K+, KS): s_AC - s_BC = s_ab - s_bc for J = 1
        return ZemachSpinFactor(s_ac, s_bc, s_ab, m_k, m_k, m_ks, m_d, J=j)

    def a0980(pair: str, m_pi_channel: sp.Symbol) -> sp.Expr:
        s, ma, mb, _ = pairs[pair]
        return CoupledChannelBreitWigner(
            s, a0_m0, a0_g_etapi, a0_g_kk, m_eta, m_pi_channel, ma, mb
        )

    components = {
        "a0980zero": a0980("ac", m_pi0),
        "phi1020": bw("phi1020", "ac", 1) * zemach_kk(1),
        "a01450plus": bw("a01450", "bc", 0),
        "a0980plus": a0980("bc", m_pi),
        "a01450zero": bw("a01450", "ac", 0),
        "f01370": bw("f01370", "ac", 0),
        "f21270": bw("f21270", "ac", 2) * zemach_kk(2),
        "a0980minus": a0980("ab", m_pi),
    }
    couplings: dict[str, sp.Expr] = {
        name: symbol(f"C_{{{LATEX[name]}}}", cmath.rect(*COUPLINGS[name]))
        for name in COMPONENTS
    }
    return DalitzModel(
        components=components,
        couplings=couplings,
        parameter_defaults=defaults,
        variables=(m2_kskm, m2_kskp),
        masses={"K": m_k, "KS": m_ks, "D": m_d},
        reference=REFERENCE,
    )


def equal_phase_bins(
    amplitude: Callable[[DataSample], np.ndarray],
    sample: DataSample,
    n_bins: int,
) -> np.ndarray:
    r"""Bin number :math:`\pm 1, \dots, \pm N` in CLEO's equal-:math:`\Delta\delta_D` binning.

    As in CLEO, PRD 82, 112006, Eq. (6): bin :math:`i` contains the points with
    :math:`m^2_+ < m^2_-` and :math:`2\pi(i - 3/2)/N < \Delta\delta_D < 2\pi(i -
    1/2)/N`, with :math:`\Delta\delta_D(m^2_+, m^2_-) = \delta_D(m^2_+, m^2_-) -
    \delta_D(m^2_-, m^2_+)`; bin :math:`-i` is its mirror image. CLEO's
    :math:`f_D(m^2_+, m^2_-)` is :math:`A(s_{ab} = m^2_+, s_{bc} = m^2_-)` here (see the
    module docstring), so bin :math:`i > 0` lies at :math:`s_{ab} < s_{bc}`.

    Args:
        amplitude: Function of a sample with ``m2_kskm`` and ``m2_kskp`` that returns
            the complex amplitude, e.g. from
            :func:`tensorwaves.function.sympy.create_parametrized_function` of
            :attr:`.DalitzModel.amplitude`.

        sample: Events.

        n_bins: :math:`N`.
    """
    swapped = {"m2_kskm": sample["m2_kskp"], "m2_kskp": sample["m2_kskm"]}
    delta = np.angle(amplitude(sample)) - np.angle(amplitude(swapped))
    upper = np.asarray(sample["m2_kskm"]) < np.asarray(sample["m2_kskp"])
    delta = np.where(upper, delta, -delta)
    width = 2 * np.pi / n_bins
    index = np.floor(np.mod(delta + width / 2, 2 * np.pi) / width).astype(int) + 1
    return np.where(upper, index, -index)
