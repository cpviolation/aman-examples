r"""The LHCb 2016 :math:`D^0 \to K^0_S K^- \pi^+` and :math:`D^0 \to K^0_S K^+ \pi^-` models.

The isobar models of LHCb, PRD 93 (2016) 052018 (arXiv:1509.06628), one for each mode
and each of the two parametrisations of the :math:`K\pi` S-wave used there, GLASS and
LASS (``s_wave="glass"`` or ``"lass"``). The terms (Tables 5 and 6) are:

- :math:`K^*(892)^\pm`, :math:`K^*(1410)^\pm` and the :math:`(K^0_S\pi)^\pm` S-wave on
  :math:`m^2(K^0_S\pi)`;
- :math:`K^*(892)^0`, :math:`K^*(1410)^0`, :math:`K^*_2(1430)^0` (GLASS only) and the
  :math:`(K\pi)^0` S-wave on :math:`m^2(K\pi)`;
- :math:`a_0(980)^\pm` (not in the GLASS model of :math:`K^0_S K^- \pi^+`),
  :math:`a_2(1320)^-` (:math:`K^0_S K^- \pi^+` only), :math:`a_0(1450)^\pm`,
  :math:`\rho(1450)^\pm` and :math:`\rho(1700)^\pm` (each in three of the four models)
  on :math:`m^2(K^0_S K)`.

Particles are labelled :math:`a = K^0_S`, :math:`b = \pi^\pm`, :math:`c = K^\mp`; the
kinematic variables are :math:`s_{ab} = m^2(K^0_S\pi)` (``m2_kspi``) and :math:`s_{bc} =
m^2(K\pi)` (``m2_kpi``), with the charges of the mode, so the same functions describe
both modes.

Each term is :math:`a_R e^{i\phi_R} B^D_J(p, p_0)\, \Omega_J\, T_R(s)\, B^R_J(q, q_0)`
(Eq. 2), with Blatt-Weisskopf factors of radii :math:`d_D = 5.0\,\mathrm{GeV}^{-1}` and
:math:`d_R = 1.5\,\mathrm{GeV}^{-1}`, the spin factors of Table 3
(:class:`.CovariantSpinFactor`) in the particle order of Table 4, and the lineshapes
:class:`.RelativisticBreitWigner`, :class:`.GounarisSakurai` (:math:`\rho`), a Flatté
form (:math:`a_0(980)`, :class:`.CoupledChannelBreitWigner` divided by :math:`g_{K\bar
K}`, with :math:`g^2_{K\bar K}/g^2_{\eta\pi} = 1.03`), and :class:`.GLASS` or
:class:`.FormFactorLASS` for the :math:`K\pi` S-waves. Couplings are those of Tables 5
and 6; masses, widths and S-wave parameters those fitted in Tables 16 (GLASS) and 17
(LASS), or the nominal values of Table 12 where they were fixed. The parameters other
than the couplings are shared by the two modes.

The paper leaves some choices open. They are fixed here by reproducing its fit fractions
(Tables 5 and 6) and coherence factors (Table 9), see ``tests/test_d02kskpi.py``:

- the spin factors use :math:`m_R^2` in the projector, as written in Table 3 (with
  :math:`s_{AB}` instead, the spin-2 fractions are 2-4 times too small);
- :math:`p` is the momentum of the bachelor :math:`C` in the resonance frame; where
  :math:`m_R + m_C > m_D` (:math:`K^*(1410)`, :math:`K^*_2(1430)`), :math:`p_0^2 < 0`
  and :math:`|p_0^2|` is used;
- the matrix :math:`U` of Table 15 is used as printed, :math:`b = U b'`, although the
  entry :math:`U_{22} = 0.197` of the charged S-wave makes it non-orthogonal (0.0197
  gives an orthogonal matrix but a worse agreement);
- final-state masses are the current PDG values.

The fit fractions are then reproduced within 1% (absolute) and the coherence factors
:math:`R_{K^0_S K\pi}` and :math:`R_{K^* K}` within 0.01.
"""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np
import sympy as sp
from ampform.dynamics import BreakupMomentumSquared
from particle.particle import literals as lp

from aman_examples.d02kspipi import DalitzModel
from aman_examples.dynamics import (
    GLASS,
    BlattWeisskopfRatio,
    BreakupMomentum,
    CoupledChannelBreitWigner,
    CovariantSpinFactor,
    FormFactorLASS,
    GounarisSakurai,
    RelativisticBreitWigner,
)

#: Decay modes.
MODES = ("KS K- pi+", "KS K+ pi-")
#: Parametrisations of the K pi S-wave.
S_WAVES = ("glass", "lass")

#: Couplings (magnitude, phase in degrees) of LHCb, PRD 93, 052018, Tables 5 and 6.
COUPLINGS: dict[tuple[str, str], dict[str, tuple[float, float]]] = {
    ("KS K- pi+", "glass"): {
        "Kst892c": (1.0, 0.0),
        "Kst1410c": (4.3, -160.0),
        "Swavec": (0.62, -67.0),
        "Kst892n": (0.213, -108.0),
        "Kst1410n": (6.0, -179.0),
        "K2st1430n": (3.2, -172.0),
        "Swaven": (2.5, 50.0),
        "a21320": (0.19, -129.0),
        "a01450": (0.52, -82.0),
        "rho1450": (1.6, -177.0),
        "rho1700": (0.38, -70.0),
    },
    ("KS K- pi+", "lass"): {
        "Kst892c": (1.0, 0.0),
        "Kst1410c": (5.83, -143.0),
        "Swavec": (1.13, -59.0),
        "Kst892n": (0.210, -101.5),
        "Kst1410n": (3.9, -174.0),
        "Swaven": (1.28, 75.0),
        "a0980": (1.07, 82.0),
        "a21320": (0.17, -128.0),
        "a01450": (0.43, -49.0),
        "rho1450": (1.3, -144.0),
    },
    ("KS K+ pi-", "glass"): {
        "Kst892c": (1.0, 0.0),
        "Kst1410c": (4.7, -106.0),
        "Swavec": (0.58, -164.0),
        "Kst892n": (0.410, 176.0),
        "Kst1410n": (6.2, 175.0),
        "K2st1430n": (6.3, -139.0),
        "Swaven": (3.7, 100.0),
        "a0980": (1.8, 64.0),
        "a01450": (0.44, -140.0),
        "rho1450": (2.3, -60.0),
        "rho1700": (1.04, 4.0),
    },
    ("KS K+ pi-", "lass"): {
        "Kst892c": (1.0, 0.0),
        "Kst1410c": (9.1, -79.0),
        "Swavec": (1.16, -101.0),
        "Kst892n": (0.427, -175.0),
        "Kst1410n": (4.2, 165.0),
        "Swaven": (1.7, 144.0),
        "a0980": (3.8, 126.0),
        "a01450": (0.86, -110.0),
        "rho1700": (1.25, 39.0),
    },
}
#: Fit fractions (%) of LHCb, PRD 93, 052018, Tables 5 and 6.
FIT_FRACTIONS: dict[tuple[str, str], dict[str, float]] = {
    ("KS K- pi+", "glass"): {
        "Kst892c": 57.0,
        "Kst1410c": 5.0,
        "Swavec": 12.0,
        "Kst892n": 2.5,
        "Kst1410n": 9.0,
        "K2st1430n": 3.4,
        "Swaven": 11.0,
        "a21320": 0.20,
        "a01450": 1.2,
        "rho1450": 1.3,
        "rho1700": 0.12,
    },
    ("KS K- pi+", "lass"): {
        "Kst892c": 56.9,
        "Kst1410c": 9.6,
        "Swavec": 11.7,
        "Kst892n": 2.47,
        "Kst1410n": 3.8,
        "Swaven": 18.0,
        "a0980": 4.0,
        "a21320": 0.15,
        "a01450": 0.74,
        "rho1450": 1.4,
    },
    ("KS K+ pi-", "glass"): {
        "Kst892c": 29.5,
        "Kst1410c": 3.1,
        "Swavec": 5.4,
        "Kst892n": 4.82,
        "Kst1410n": 5.2,
        "K2st1430n": 7.0,
        "Swaven": 12.0,
        "a0980": 11.0,
        "a01450": 0.45,
        "rho1450": 1.5,
        "rho1700": 0.5,
    },
    ("KS K+ pi-", "lass"): {
        "Kst892c": 28.8,
        "Kst1410c": 11.9,
        "Swavec": 6.3,
        "Kst892n": 5.17,
        "Kst1410n": 2.2,
        "Swaven": 17.0,
        "a0980": 26.0,
        "a01450": 1.5,
        "rho1700": 0.53,
    },
}
#: Sums of the fit fractions (%), LHCb, PRD 93, 052018, Tables 20-23.
FIT_FRACTION_SUMS = {
    ("KS K- pi+", "glass"): 103.0,
    ("KS K- pi+", "lass"): 109.1,
    ("KS K+ pi-", "glass"): 80.7,
    ("KS K+ pi-", "lass"): 99.0,
}
#: Reference component: coupling fixed to 1.
REFERENCE = "Kst892c"

#: Breit-Wigner and Gounaris-Sakurai masses and widths (GeV): Table 16 (GLASS) or 17
#: (LASS) where fitted, Table 12 otherwise.
RESONANCES: dict[str, dict[str, tuple[float, float]]] = {
    "glass": {
        "Kst892c": (0.8931, 0.0469),
        "Kst1410c": (1.414, 0.210),
        "Kst892n": (0.89594, 0.0487),
        "Kst1410n": (1.426, 0.270),
        "K2st1430n": (1.4324, 0.109),
        "a21320": (1.3181, 0.1098),
        "a01450": (1.430, 0.265),
        "rho1450": (1.182, 0.410),
        "rho1700": (1.530, 0.259),
    },
    "lass": {
        "Kst892c": (0.8934, 0.0474),
        "Kst1410c": (1.437, 0.232),
        "Kst892n": (0.89594, 0.0487),
        "Kst1410n": (1.404, 0.232),
        "K2st1430n": (1.4324, 0.109),
        "a21320": (1.3181, 0.1098),
        "a01450": (1.458, 0.282),
        "rho1450": (1.208, 0.389),
        "rho1700": (1.552, 0.259),
    },
}
#: K*0(1430) mass and width (GeV) in the K pi S-waves, Table 12.
K0STAR1430 = (1.435, 0.279)
#: a0(980) Flatté: mass (GeV; Table 12 for GLASS, Table 17 for LASS), g_etapi (GeV)
#: and g_KK^2 / g_etapi^2 (Table 12).
A0980 = {
    "glass": {"m0": 0.980, "g_etapi": 0.324, "ratio": 1.03},
    "lass": {"m0": 0.925, "g_etapi": 0.324, "ratio": 1.03},
}
#: Matrices U of Table 15, b = U b' (charged and neutral S-wave), as printed.
LASS_U = {
    "c": ((-0.460, 0.702, -0.543), (0.776, 0.197, -0.631), (-0.433, -0.711, -0.554)),
    "n": ((-0.452, -0.676, -0.582), (0.776, 0.0243, -0.631), (-0.440, 0.737, -0.513)),
}
#: K pi S-wave parameters ("c": charged, "n": neutral): GLASS F, phi_F, phi_S (rad),
#: a, r (GeV^-1) of Table 16; LASS b' (Table 17), a (Table 12) and r (Table 17).
S_WAVE_PARAMETERS: dict[str, dict[str, dict[str, Any]]] = {
    "glass": {
        "c": {"F": 1.785, "phiF": 0.28, "phiS": 2.8, "a": 4.7, "r": -5.3},
        "n": {"F": 0.15, "phiF": -2.5, "phiS": -1.1, "a": 4.2, "r": -3.0},
    },
    "lass": {
        "c": {"b_prime": (60.0, 4.0, 3.0), "a": 1.95, "r": 1.2},
        "n": {"b_prime": (130.0, -6.0, 2.5), "a": 1.95, "r": 1.2},
    },
}
#: Blatt-Weisskopf radii (GeV^-1) of the D and resonance vertices.
RADIUS_D, RADIUS_R = 5.0, 1.5

LATEX = {
    "Kst892c": R"K^*(892)^\pm",
    "Kst1410c": R"K^*(1410)^\pm",
    "Swavec": R"(K^0_S\pi)^\pm_\mathrm{S}",
    "Kst892n": R"K^*(892)^0",
    "Kst1410n": R"K^*(1410)^0",
    "K2st1430n": R"K^*_2(1430)^0",
    "Swaven": R"(K\pi)^0_\mathrm{S}",
    "a0980": R"a_0(980)^\pm",
    "a21320": R"a_2(1320)^\pm",
    "a01450": R"a_0(1450)^\pm",
    "rho1450": R"\rho(1450)^\pm",
    "rho1700": R"\rho(1700)^\pm",
}

#: Kinematic variables: m^2(KS pi) and m^2(K pi), in GeV^2
m2_kspi, m2_kpi = sp.symbols("m2_kspi m2_kpi", positive=True)


def lass_b(s_wave_channel: str) -> tuple[float, float, float]:
    """LASS form-factor coefficients :math:`b = U b'` of the charged (``"c"``) or neutral (``"n"``) S-wave."""
    b_prime = np.asarray(S_WAVE_PARAMETERS["lass"][s_wave_channel]["b_prime"])
    return tuple(float(x) for x in np.asarray(LASS_U[s_wave_channel]) @ b_prime)


def components_of(mode: str, s_wave: str = "glass") -> tuple[str, ...]:
    """Components of the model of one mode, in the order of Tables 5 and 6."""
    return tuple(COUPLINGS[mode, s_wave])


def formulate_model(  # ruff: ignore[too-many-locals, too-many-statements, complex-structure]
    mode: str = "KS K- pi+",
    s_wave: str = "glass",
    final_state_masses: tuple[float, float, float, float] | None = None,
) -> DalitzModel:
    r"""Build an LHCb 2016 :math:`D^0 \to K^0_S K^\mp \pi^\pm` model as SymPy expressions.

    Args:
        mode: ``"KS K- pi+"`` or ``"KS K+ pi-"``.

        s_wave: :math:`K\pi` S-wave parametrisation and model, ``"glass"`` or
            ``"lass"``.

        final_state_masses: :math:`(m_{K^0_S}, m_{\pi^\pm}, m_{K^\pm}, m_{D^0})` in
            GeV; PDG values by default.
    """
    if mode not in MODES:
        msg = f"Unknown mode {mode!r}, expected one of {MODES}"
        raise ValueError(msg)
    if s_wave not in S_WAVES:
        msg = f"Unknown S-wave {s_wave!r}, expected one of {S_WAVES}"
        raise ValueError(msg)
    if final_state_masses is None:
        final_state_masses = (
            lp.K_S_0.mass / 1e3,
            lp.pi_plus.mass / 1e3,
            lp.K_plus.mass / 1e3,
            lp.D_0.mass / 1e3,
        )
    defaults: dict[sp.Symbol, Any] = {}

    def symbol(name: str, value: Any, **assumptions: bool) -> sp.Symbol:
        s = sp.Symbol(name, **assumptions)
        defaults[s] = value
        return s

    m_ks = symbol(R"m_{K^0_S}", final_state_masses[0], positive=True)
    m_pi = symbol(R"m_{\pi^\pm}", final_state_masses[1], positive=True)
    m_k = symbol(R"m_{K^\pm}", final_state_masses[2], positive=True)
    m_d = symbol(R"m_{D^0}", final_state_masses[3], positive=True)
    m_eta = symbol(R"m_{\eta}", lp.eta.mass / 1e3, positive=True)
    s_kspi, s_kpi = m2_kspi, m2_kpi
    s_ksk = m_d**2 + m_ks**2 + m_pi**2 + m_k**2 - s_kspi - s_kpi
    d_d = symbol("d_D", RADIUS_D, positive=True)
    d_r = symbol("d_R", RADIUS_R, positive=True)

    resonances = {
        key: (
            symbol(f"m_{{{LATEX[key]}}}", m0, positive=True),
            symbol(Rf"\Gamma_{{{LATEX[key]}}}", width, positive=True),
        )
        for key, (m0, width) in RESONANCES[s_wave].items()
    }
    # (s_AB, s_BC, s_AC, A, B, C) in the particle order of Table 4
    channels = {
        "kspi": (s_kspi, s_kpi, s_ksk, m_ks, m_pi, m_k),  # K*+- -> KS pi
        "kpi": (s_kpi, s_ksk, s_kspi, m_pi, m_k, m_ks),  # K*0 -> K pi
        "ksk": (s_ksk, s_kspi, s_kpi, m_k, m_ks, m_pi),  # rho, a -> KS K
    }

    def barriers(channel: str, m0: sp.Expr, j: int) -> sp.Expr:
        if j == 0:
            return sp.Integer(1)
        s, _, _, ma, mb, mc = channels[channel]
        q = BreakupMomentum(sp.sqrt(s), ma, mb)
        q0 = BreakupMomentum(m0, ma, mb)
        p = sp.sqrt(BreakupMomentumSquared(s, m_d, mc))
        p0 = sp.sqrt(sp.Abs(BreakupMomentumSquared(m0**2, m_d, mc)))
        return BlattWeisskopfRatio(p, p0, d_d, j) * BlattWeisskopfRatio(q, q0, d_r, j)

    def spin_factor(channel: str, m0: sp.Expr, j: int) -> sp.Expr:
        if j == 0:
            return sp.Integer(1)
        s_ab, s_bc, s_ac, ma, mb, mc = channels[channel]
        return CovariantSpinFactor(s_ab, s_bc, s_ac, ma, mb, mc, m_d, m0, J=j)

    def bw(key: str, channel: str, j: int) -> sp.Expr:
        m0, gamma0 = resonances[key]
        s, _, _, ma, mb, _ = channels[channel]
        lineshape = RelativisticBreitWigner(s, m0, gamma0, ma, mb, d_r, L=j)
        return barriers(channel, m0, j) * spin_factor(channel, m0, j) * lineshape

    def gs(key: str) -> sp.Expr:
        m0, gamma0 = resonances[key]
        s, _, _, ma, mb, _ = channels["ksk"]
        lineshape = GounarisSakurai(s, m0, gamma0, ma, mb, d_r)
        return barriers("ksk", m0, 1) * spin_factor("ksk", m0, 1) * lineshape

    def flatte() -> sp.Expr:
        par = A0980[s_wave]
        m0 = symbol(R"m_{a_0(980)}", par["m0"], positive=True)
        g_etapi = symbol(R"g_{\eta\pi}", par["g_etapi"], positive=True)
        ratio = symbol(R"g^2_{K\bar{K}}/g^2_{\eta\pi}", par["ratio"], positive=True)
        g_kk = g_etapi * sp.sqrt(ratio)
        cc = CoupledChannelBreitWigner(s_ksk, m0, g_etapi, g_kk, m_eta, m_pi, m_k, m_ks)
        return cc / g_kk

    k0_m0 = symbol(R"m_{K^*_0(1430)}", K0STAR1430[0], positive=True)
    k0_width = symbol(R"\Gamma_{K^*_0(1430)}", K0STAR1430[1], positive=True)

    def kpi_swave(channel: str) -> sp.Expr:
        key = {"kspi": "c", "kpi": "n"}[channel]
        label = {"c": R"\pm", "n": "0"}[key]
        s, _, _, ma, mb, mc = channels[channel]
        par = S_WAVE_PARAMETERS[s_wave][key]

        def p(name: str, value: float, *, shared: bool = False) -> sp.Symbol:
            return symbol(name if shared else f"{name}^{{{label}}}", value)

        if s_wave == "glass":
            return GLASS(
                s,
                k0_m0,
                k0_width,
                ma,
                mb,
                p("a", par["a"]),
                p("r", par["r"]),
                p("F", par["F"]),
                p(R"\phi_F", par["phiF"]),
                p(R"\phi_S", par["phiS"]),
            )
        b1, b2, b3 = lass_b(key)
        center = (ma + mb + m_d - mc) / 2
        return FormFactorLASS(
            s,
            k0_m0,
            k0_width,
            ma,
            mb,
            p("a", par["a"], shared=True),
            p("r", par["r"], shared=True),
            p("b_1", b1),
            p("b_2", b2),
            p("b_3", b3),
            center,
        )

    builders = {
        "Kst892c": lambda: bw("Kst892c", "kspi", 1),
        "Kst1410c": lambda: bw("Kst1410c", "kspi", 1),
        "Swavec": lambda: kpi_swave("kspi"),
        "Kst892n": lambda: bw("Kst892n", "kpi", 1),
        "Kst1410n": lambda: bw("Kst1410n", "kpi", 1),
        "K2st1430n": lambda: bw("K2st1430n", "kpi", 2),
        "Swaven": lambda: kpi_swave("kpi"),
        "a0980": flatte,
        "a21320": lambda: bw("a21320", "ksk", 2),
        "a01450": lambda: bw("a01450", "ksk", 0),
        "rho1450": lambda: gs("rho1450"),
        "rho1700": lambda: gs("rho1700"),
    }
    components = {name: builders[name]() for name in components_of(mode, s_wave)}
    couplings: dict[str, sp.Expr] = {
        name: symbol(f"C_{{{LATEX[name]}}}", cmath.rect(magnitude, math.radians(phase)))
        for name, (magnitude, phase) in COUPLINGS[mode, s_wave].items()
    }
    used = set().union(*(c.free_symbols for c in components.values()))
    used |= set(couplings.values())
    return DalitzModel(
        components=components,
        couplings=couplings,
        parameter_defaults={k: v for k, v in defaults.items() if k in used},
        variables=(m2_kspi, m2_kpi),
        masses={"KS": m_ks, "pi": m_pi, "K": m_k, "D": m_d},
        reference=REFERENCE,
    )
