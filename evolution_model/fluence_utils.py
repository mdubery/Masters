import constants as const
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import beta, betainc, betaincinv, expit


def _cumulative_G(
    s: ArrayLike,
    alpha: float = const.alph,
    n_rollover: float = const.n_rollover,
) -> NDArray[np.float64]:
    """Normalized cumulative XUV fluence G(s) = I(s) / I(inf) in [0, 1)."""
    if alpha <= 1.0:
        raise ValueError(
            f"alpha must be > 1 for finite total fluence, got {alpha}"
        )
    if n_rollover <= 0.0:
        raise ValueError(f"n_rollover must be > 0, got {n_rollover}")

    s_arr = np.asarray(s, dtype=np.float64)
    shape = s_arr.shape
    s_flat = s_arr.ravel()

    p = 1.0 / n_rollover
    q = (alpha - 1.0) / n_rollover

    out = np.zeros_like(s_flat)
    lo = (s_flat > 0.0) & (s_flat <= 1.0)
    hi = s_flat > 1.0

    # Split at s = 1 (u = 0.5) so neither u nor 1 - u loses float64 precision
    if np.any(lo):
        u = expit(n_rollover * np.log(s_flat[lo]))
        out[lo] = betainc(p, q, u)
    if np.any(hi):
        v = expit(-n_rollover * np.log(s_flat[hi]))  # v = 1 - u
        out[hi] = 1.0 - betainc(q, p, v)

    return out.reshape(shape)


def _cumulative_G_inv(
    g: ArrayLike,
    alpha: float = const.alph,
    n_rollover: float = const.n_rollover,
) -> NDArray[np.float64]:
    """Exact inverse of G(s), mapping g in [0, 1) -> s = t / t_sat."""
    g_arr = np.asarray(g, dtype=np.float64)
    shape = g_arr.shape
    g_flat = g_arr.ravel()

    p = 1.0 / n_rollover
    q = (alpha - 1.0) / n_rollover
    # Exact image of s = 1 (u = 0.5); strictly safer than 0.5 for large n
    g_split = float(betainc(p, q, 0.5))

    out = np.empty_like(g_flat)
    out[g_flat <= 0.0] = 0.0
    out[g_flat >= 1.0] = np.inf

    lo = (g_flat > 0.0) & (g_flat <= g_split)
    hi = (g_flat > g_split) & (g_flat < 1.0)

    if np.any(lo):
        u = betaincinv(p, q, g_flat[lo])
        out[lo] = np.exp((np.log(u) - np.log1p(-u)) / n_rollover)
    if np.any(hi):
        v = betaincinv(q, p, 1.0 - g_flat[hi])  # v = 1 - u
        out[hi] = np.exp((np.log1p(-v) - np.log(v)) / n_rollover)

    return out.reshape(shape)


def t_strip_to_fluence(
    t_strip: ArrayLike,
    M_star: ArrayLike,
    *,
    t_start: float = const.t_start,
    t_stop: float = const.t_stop,
    alpha: float = const.alph,
    n_rollover: float = const.n_rollover,
    t_sat_solar: float = const.t_sat_sol,
) -> float | NDArray[np.float64]:
    """
    Convert stripping time t_strip to dimensionless XUV fluence fraction
    f_strip in [0, 1] for L_X(t) = L_sat * [1 + (t / t_sat)^n]^(-alpha / n).
    """
    t_arr, m_arr = np.broadcast_arrays(
        np.asarray(t_strip, dtype=np.float64),
        np.asarray(M_star, dtype=np.float64),
    )
    t_sat = t_sat_solar / m_arr

    g_start = _cumulative_G(t_start / t_sat, alpha, n_rollover)
    g_stop = _cumulative_G(t_stop / t_sat, alpha, n_rollover)
    g_strip = _cumulative_G(t_arr / t_sat, alpha, n_rollover)

    f_strip = (g_strip - g_start) / (g_stop - g_start)
    return float(f_strip.item()) if t_arr.ndim == 0 else f_strip


def fluence_to_t_strip(
    f_strip: ArrayLike,
    M_star: ArrayLike,
    *,
    t_start: float = const.t_start,
    t_stop: float = const.t_stop,
    alpha: float = const.alph,
    n_rollover: float = const.n_rollover,
    t_sat_solar: float = const.t_sat_sol,
    clip: bool = True,
    ) -> float | NDArray[np.float64]:
    """
    Invert dimensionless XUV fluence fraction f_strip in [0, 1] back to
    stripping time t_strip (in the same time units as const.T_START).
    """
    f_arr, m_arr = np.broadcast_arrays(
        np.asarray(f_strip, dtype=np.float64),
        np.asarray(M_star, dtype=np.float64),
    )
    if clip:
        f_arr = np.clip(f_arr, 0.0, 1.0)

    t_sat = t_sat_solar / m_arr
    g_start = _cumulative_G(t_start / t_sat, alpha, n_rollover)
    g_stop = _cumulative_G(t_stop / t_sat, alpha, n_rollover)

    g_hat = g_start + f_arr * (g_stop - g_start)
    t_strip = t_sat * _cumulative_G_inv(g_hat, alpha, n_rollover)
    if clip:
        t_strip = np.clip(t_strip, t_start, t_stop)

    return float(t_strip.item()) if f_arr.ndim == 0 else t_strip

def xuv_fluence_integral(
    M_star: ArrayLike,
    *,
    t_start: float = const.t_start,
    t_stop: float = const.t_stop,
    alpha: float = const.alph,
    n_rollover: float = const.n_rollover,
    t_sat_solar: float = const.t_sat_sol,
) -> float | NDArray[np.float64]:
    """
    Compute the smooth-rollover time integral
    int_{t_start}^{t_stop} [1 + (t / t_sat)^n]^(-alpha / n) dt
    in the same time units as t_start, t_stop, and t_sat_solar.
    """
    m_arr = np.asarray(M_star, dtype=np.float64)
    t_sat = t_sat_solar / m_arr

    g_start = _cumulative_G(t_start / t_sat, alpha, n_rollover)
    g_stop = _cumulative_G(t_stop / t_sat, alpha, n_rollover)

    p = 1.0 / n_rollover
    q = (alpha - 1.0) / n_rollover
    i_inf = float(beta(p, q)) / n_rollover

    integral = t_sat * i_inf * (g_stop - g_start)
    return float(integral.item()) if m_arr.ndim == 0 else integral


if __name__ == "__main__":
    from scipy.integrate import quad

    m_test = np.array([0.5, 1.0, 2.0])[:, None]
    t_test = np.geomspace(const.t_start * 1.0001, const.t_stop, 50)[None, :]

    f_vals = t_strip_to_fluence(t_test, m_test)
    t_back = fluence_to_t_strip(f_vals, m_test)
    max_rel = np.max(np.abs(t_back - t_test) / t_test)
    print(f"Max round-trip rel error: {max_rel:.3e}")

    m0 = 1.5
    t0 = float(np.sqrt(const.t_start * const.t_stop))
    t_sat0 = const.t_sat_sol / m0

    def integrand(t: float) -> float:
        return (1.0 + (t / t_sat0) ** const.n_rollover) ** (
            -const.alph / const.n_rollover
        )

    f_quad = (
        quad(integrand, const.t_start, t0)[0]
        / quad(integrand, const.t_start, const.t_stop)[0]
    )
    f_beta = t_strip_to_fluence(t0, m0)
    print(f"Quad vs betainc diff:     {abs(f_quad - f_beta):.3e}")

    