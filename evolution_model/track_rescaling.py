import numpy as np


def rescale_track(
    t_myr: np.ndarray,
    envelope_fraction: np.ndarray,
    radius_earth: np.ndarray,
    initial_X: float,
    t_strip: float,
    t_start: float,
    stripping_threshold: float,
    R_core: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Warp a track onto normalized time, envelope, and radius coordinates.

    For a retained track, the normalization endpoint is the final history
    sample, so the track runs from (0, 1, 1) to (1, 0, 0).

    For a stripped track, retained samples end at the last history point above
    the stripping threshold. The normalization endpoint is the inferred
    stripping state:

    - time: ``t_strip``;
    - envelope fraction: ``stripping_threshold``;
    - radius: ``R_core``.

    The returned track contains only retained samples. A straight segment
    from its final sample to (1, 0, 0) represents the extrapolation to the
    stripping endpoint.

    The warp is:

    - ``tau = log(t / t_start) / log(t_end / t_start)``;
    - ``chi_X = log(X / X_end) / log(initial_X / X_end)``;
    - ``chi_R = (R - R_end) / (R_initial - R_end)``.

    Consequently, ``tau_strip`` is calculated with the same denominator as
    ``tau`` and is definitionally 1 for a finite stripping time.
    """
    t_myr = np.asarray(t_myr, dtype=np.float64)
    envelope_fraction = np.asarray(envelope_fraction, dtype=np.float64)
    radius_earth = np.asarray(radius_earth, dtype=np.float64)
    if (
        not len(t_myr)
        or len(t_myr) != len(envelope_fraction)
        or len(t_myr) != len(radius_earth)
    ):
        raise ValueError(
            "Track time, envelope, and radius arrays must have equal non-zero lengths"
        )

    has_stripped = np.isfinite(t_strip)
    if has_stripped:
        stripped_indices = np.flatnonzero(envelope_fraction <= stripping_threshold)
        if not len(stripped_indices):
            raise ValueError("Stripping time is finite but history has no stripped point")
        above_threshold_indices = np.flatnonzero(
            envelope_fraction > stripping_threshold
        )
        end_idx = int(above_threshold_indices[-1]) if len(above_threshold_indices) else -1
        if end_idx < 0:
            nan = np.array([np.nan], dtype=np.float64)
            return t_myr[:1], nan, nan.copy(), nan.copy(), 1.0
    else:
        end_idx = len(t_myr) - 1

    t_rescale = t_myr[: end_idx + 1]
    envelope_rescale = envelope_fraction[: end_idx + 1]
    radius_rescale = radius_earth[: end_idx + 1]

    if len(t_rescale) == 1 and has_stripped:
        return (
            t_rescale,
            np.zeros(1, dtype=np.float64),
            np.ones(1, dtype=np.float64),
            np.ones(1, dtype=np.float64),
            1.0,
        )

    if len(t_rescale) == 1:
        return (
            t_rescale,
            np.zeros(1, dtype=np.float64),
            np.ones(1, dtype=np.float64),
            np.ones(1, dtype=np.float64),
            np.nan,
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        t_end = t_strip if has_stripped else t_rescale[-1]
        x_end = stripping_threshold if has_stripped else envelope_rescale[-1]
        r_end = R_core if has_stripped else radius_rescale[-1]

        t_denom = np.log(t_end / t_start)
        x_denom = np.log(initial_X / x_end)
        r_denom = radius_rescale[0] - r_end

        if np.isfinite(t_denom) and t_denom != 0.0:
            T_re = np.log(t_rescale / t_start) / t_denom
            T_re[0] = 0.0
            if not has_stripped:
                T_re[-1] = 1.0
        else:
            T_re = np.full_like(t_rescale, np.nan)

        if np.isfinite(x_denom) and x_denom != 0.0:
            X_re = np.log(envelope_rescale / x_end) / x_denom
            X_re[0] = 1.0
            if not has_stripped:
                X_re[-1] = 0.0
        else:
            X_re = np.full_like(envelope_rescale, np.nan)

        if np.isfinite(r_denom) and r_denom != 0.0:
            R_re = (radius_rescale - r_end) / r_denom
            R_re[0] = 1.0
            if not has_stripped:
                R_re[-1] = 0.0
        else:
            R_re = np.full_like(radius_rescale, np.nan)

    t_strip_re = (
        float(np.log(t_strip / t_start) / t_denom)
        if has_stripped and np.isfinite(t_denom)
        else np.nan
    )
    return t_rescale, T_re, X_re, R_re, t_strip_re
