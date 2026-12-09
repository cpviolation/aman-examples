r"""Independent NumPy implementation of the BaBar 2010 :math:`D^0 \to K^0_S K^+ K^-` model.

Written directly from BaBar PRD 78, 034023 (Eq. 6, relativistic Breit-Wigner with
Blatt-Weisskopf factors, Zemach tensors) and PRD 72, 052008 (Eq. 5, coupled-channel
Breit-Wigner), with the inputs of :mod:`aman_examples.d02kskk`. Variables: ``s_p`` =
:math:`m^2(K^0_S K^+)`, ``s_m`` = :math:`m^2(K^0_S K^-)`.
"""

from __future__ import annotations

import numpy as np

RADIUS = 1.5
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


def momentum(m, ma, mb):
    return np.sqrt((m**2 - (ma + mb) ** 2) * (m**2 - (ma - mb) ** 2)) / (2 * m)


def barrier(z, spin):
    return [1 + 0 * z, 1 + z**2, 9 + 3 * z**2 + z**4][spin]


def breit_wigner(s, m0, width, ma, mb, mc, md, spin):  # ruff: ignore[too-many-positional-arguments]
    m = np.sqrt(s)
    p, p0 = momentum(m, ma, mb), momentum(m0, ma, mb)
    f_r = np.sqrt(barrier(p0 * RADIUS, spin) / barrier(p * RADIUS, spin))
    f_d = 1.0
    if spin:
        q, q0 = momentum(md, m, mc), momentum(md, m0, mc)
        f_d = np.sqrt(barrier(q0 * RADIUS, spin) / barrier(q * RADIUS, spin))
    gamma = width * (p / p0) ** (2 * spin + 1) * (m0 / m) * f_r**2
    return f_r * f_d / (m0**2 - s - 1j * m0 * gamma)


def coupled_channel(s, mk1, mk2, m_eta, m_pi):
    m0, g_etapi, g_kk = 0.999, 0.324, 0.537
    m = np.sqrt(s)
    rho_kk = 2 * momentum(m, mk1, mk2) / m
    rho_etapi = 2 * momentum(m, m_eta, m_pi) / m
    return g_kk / (m0**2 - s - 1j * (rho_etapi * g_etapi**2 + rho_kk * g_kk**2))


def components(s_p, s_m, masses):
    """Amplitudes without couplings. ``masses``: K, KS, D, eta, pi0, pi+ (GeV)."""
    mk, mks, md, m_eta, m_pi0, m_pi = masses
    s_0 = md**2 + mks**2 + 2 * mk**2 - s_p - s_m
    # phi: Zemach J=1 for K+K- with spectator KS: m2(KS K-) - m2(KS K+)
    z1 = s_m - s_p
    # J=2 with equal daughter masses
    z2 = (
        z1**2
        - (s_0 - 2 * (md**2 + mks**2) + (md**2 - mks**2) ** 2 / s_0)
        * (s_0 - 4 * mk**2)
        / 3
    )
    return {
        "a0980zero": coupled_channel(s_0, mk, mk, m_eta, m_pi0),
        "phi1020": breit_wigner(s_0, 1.01955, 0.00460, mk, mk, mks, md, 1) * z1,
        "a01450plus": breit_wigner(s_p, 1.474, 0.265, mks, mk, mk, md, 0),
        "a0980plus": coupled_channel(s_p, mks, mk, m_eta, m_pi),
        "a01450zero": breit_wigner(s_0, 1.474, 0.265, mk, mk, mks, md, 0),
        "f01370": breit_wigner(s_0, 1.434, 0.173, mk, mk, mks, md, 0),
        "f21270": breit_wigner(s_0, 1.2754, 0.1851, mk, mk, mks, md, 2) * z2,
        "a0980minus": coupled_channel(s_m, mks, mk, m_eta, m_pi),
    }


def amplitude(s_p, s_m, masses):
    amplitudes = components(s_p, s_m, masses)
    return sum(
        mag * np.exp(1j * phase) * amplitudes[name]
        for name, (mag, phase) in COUPLINGS.items()
    )
