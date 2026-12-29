"""NOTICE: not a faithful copy of the method of Baysal et al. (2014). Two settings are PLACEHOLDERS: the maximum length of a compression episode
T_PISA_MAX_MIN = 120 min and the gap length that ends one T_DROPOUT_MAX_MIN = 30 min (their rules d and e name these limits, but the paper gives no
values). The ramp and prior SD used to reset the Kalman state after a dropout are also our own choices (src/baysal_config.py). Results of this
code must not be described as results of their method. Its result files are not part of this release.

Real-time PISA detector after Baysal et al. 2014 (rules a-f), CGM only.

Entry at valid reading k:  (a) k>=3  (b) g'_k < g'_in  (c) g'_k/g'_{k-1} > g'_ratio  OR  g'_{k-1} > 0.
Ongoing PISA continues until: (d) it lasted >= t_PISA,max, (e) gap to previous reading >= t_dropout,max,
or (f) g'_k > g'_out AND one of: (i) g_k > Kalman estimate, (ii) n_PISA>=3 and g''_k<0 and g''_{k-1}<0,
(iii) g'_{k-3}/g'_{k-1} and g'_{k-3}/g'_k both in [1-band, 1+band], (iv) same with g'_{k-4}.
g'_k = (g_k - g_{k-1}) / (t_k - t_{k-1}) in mg/dL/min over consecutive VALID readings.
Readings marked PISA are not used to update the Kalman filter (the filter coasts), as the algorithm withholds them.
Adaptations: Cameron et al. 2012 (related_papers/R14_Kalman_filter.pdf) describes the filter only in words - estimates
and predictions every minute, updated when a reading arrives, variable sample times, prediction continues through
dropouts and is reset gradually to 140 mg/dL after 20 min without signal. Its equations (Appendix A) are NOT in the PDF.
We therefore use our own constant-velocity filter with (q, r) fitted on training data, plus the described reset to
140 mg/dL after 20 min without signal (the length of the ramp, 20 min, and the prior SD, 50 mg/dL, are our choices); t_PISA,max and t_dropout,max are PLACEHOLDERS (baysal_config).
If a PISA is ended on reading k, k is then tested as a possible new entry.
"""
from __future__ import annotations
import numpy as np
from .baysal_config import (T_PISA_MAX_MIN, T_DROPOUT_MAX_MIN, RESET_AFTER_MIN, RESET_RAMP_MIN, RESET_MGDL,
                            RESET_SD)


def _ratio_ok(num, den, lo, hi):
    if den == 0 or np.isnan(num) or np.isnan(den):
        return False
    return lo <= num / den <= hi


def baysal_detect(t_min: np.ndarray, g: np.ndarray, p: dict, q: float, r: float,
                  t_pisa_max=T_PISA_MAX_MIN, t_dropout_max=T_DROPOUT_MAX_MIN) -> np.ndarray:
    """t_min: minutes (float array), g: glucose with NaN for missing. Returns bool flag per row (True = PISA)."""
    gin, gout, gratio = p["g_in"], p["g_out"], p["g_ratio"]
    lo, hi = 1 - p["band"], 1 + p["band"]
    flag = np.zeros(len(g), bool)
    valid = np.flatnonzero(~np.isnan(g))
    tv = t_min[valid]; gv = g[valid]
    n = len(valid)
    rate = np.full(n, np.nan)                       # g'_k per valid reading
    x0 = x1 = 0.0; P00 = P01 = P11 = 0.0; init = False; tlast = 0.0
    in_pisa = False; n_pisa = 0; t_first = 0.0
    for k in range(n):
        t, y = tv[k], gv[k]
        if k >= 1:
            rate[k] = (y - gv[k - 1]) / (t - tv[k - 1])
        # --- Kalman prediction to t (estimate for this reading, made without it)
        if not init:
            x0, x1, P00, P01, P11, init = y, 0.0, r, 0.0, 1.0, True
            est = y
        else:
            dt = t - tlast
            x0p = x0 + dt * x1
            P00 = P00 + dt * (2 * P01) + dt * dt * P11 + q * dt ** 3 / 3
            P01 = P01 + dt * P11 + q * dt ** 2 / 2
            P11 = P11 + q * dt
            x0 = x0p
            if dt > RESET_AFTER_MIN:         # Cameron 2012: after 20 min without signal, predictions are
                w = min(1.0, (dt - RESET_AFTER_MIN) / RESET_RAMP_MIN)   # gradually reset to a constant 140 mg/dL
                x0 = (1 - w) * x0 + w * RESET_MGDL; x1 = (1 - w) * x1
                P00 = (1 - w) * P00 + w * RESET_SD ** 2; P01 *= (1 - w); P11 = (1 - w) * P11 + w * 1.0
            est = x0
        flagged = False
        gap = t - tv[k - 1] if k >= 1 else 0.0
        if in_pisa:
            ended = False
            if (tv[k - 1] - t_first) >= t_pisa_max:                       # d
                ended = True
            elif gap >= t_dropout_max:                                     # e
                ended = True
            elif rate[k] > gout:                                           # f
                i = est < y
                ii = (n_pisa >= 3 and k >= 2 and (rate[k] - rate[k - 1]) / (t - tv[k - 1]) < 0 and
                      k >= 3 and (rate[k - 1] - rate[k - 2]) / (tv[k - 1] - tv[k - 2]) < 0)
                iii = (k >= 3 and _ratio_ok(rate[k - 3], rate[k - 1], lo, hi) and _ratio_ok(rate[k - 3], rate[k], lo, hi))
                iv = (k >= 4 and _ratio_ok(rate[k - 4], rate[k - 1], lo, hi) and _ratio_ok(rate[k - 4], rate[k], lo, hi))
                ended = bool(i or ii or iii or iv)
            if ended:
                in_pisa = False; n_pisa = 0
            else:
                flagged = True
        if not in_pisa:                                                    # entry rules (also right after an end)
            if k >= 2 and rate[k] < gin and (rate[k - 1] > 0 or (rate[k - 1] != 0 and rate[k] / rate[k - 1] > gratio)):
                in_pisa = True; flagged = True; n_pisa = 0; t_first = t
        if flagged:
            n_pisa += 1
            flag[valid[k]] = True
            # coast: the marked reading is withheld from the filter
        else:
            # measurement update
            S = P00 + r
            K0, K1 = P00 / S, P01 / S
            inn = y - x0
            x0 += K0 * inn; x1 += K1 * inn
            P11_new = P11 - K1 * P01
            P01_new = P01 - K1 * P00
            P00_new = (1 - K0) * P00
            P00, P01, P11 = P00_new, P01_new, P11_new
        tlast = t
    return flag
