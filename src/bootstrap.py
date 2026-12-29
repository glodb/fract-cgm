"""Patient-level bootstrap: resample PERSONS (patient_id) with replacement, pool their counts over all
injection seeds, recompute the metric. The interval therefore reflects between-patient variation, which the
injection seeds cannot show (they re-inject into the same days)."""
from __future__ import annotations
import numpy as np, pandas as pd
from .protocol import BOOT_N, BOOT_SEED

def _div(n, d):
    n = np.asarray(n, float); d = np.asarray(d, float)
    return np.where(d > 0, n / np.where(d > 0, d, 1.0), np.nan)


PISA_METRICS = {
    "pisa_recall": lambda t: _div(t.det, t.n_pisa),
    "false_alarms_per_day": lambda t: _div(t.false, t.days),
    "precision_pisa": lambda t: _div(t.pisa_hit, t.pisa_hit + t.false),
    "reading_tpr_pct": lambda t: 100 * _div(t.tp, t.tp + t.fn),
    "reading_fpr_pct": lambda t: 100 * _div(t.fp, t.fp + t.tn),
    "attenuated_reading_tpr_pct": lambda t: 100 * _div(t.a_tp, t.a_tp + t.a_fn),
}
EVENT_METRICS = {
    "event_recall": lambda t: _div(t.n_det, t.n_events),
    "event_recall_any": lambda t: _div(t.n_det_any, t.n_events),
    "event_recall_ex_drift": lambda t: _div(t.n_det_xd, t.n_events_xd),
    "event_recall_ex_dropout": lambda t: _div(t.n_det_xo, t.n_events_xo),
    "false_alarms_per_day": lambda t: _div(t.n_eps - t.true_eps, t.days),
    "precision": lambda t: _div(t.true_eps, t.n_eps),
    "reading_tpr": lambda t: _div(t.tp, t.tp + t.fn),
    "reading_fpr": lambda t: _div(t.fp, t.fp + t.tn),
}


def boot_ci(per: pd.DataFrame, group_cols: list[str], metrics: dict, n=BOOT_N, seed=BOOT_SEED, alpha=0.05) -> pd.DataFrame:
    """per: one row per (series, injection seed, group...) with count columns and `pid`. Returns point estimate and
    percentile CI per group and metric, plus the number of persons resampled."""
    rng = np.random.default_rng(seed); out = []
    for key, g in per.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        cnt = g.drop(columns=[c for c in g.columns if c in group_cols or c in ("inj_seed",)]).groupby("pid").sum(numeric_only=True)
        persons = cnt.index.to_numpy(); C = cnt.to_numpy(float); cols = list(cnt.columns)
        tot = pd.Series(C.sum(0), index=cols)
        idx = rng.integers(0, len(persons), size=(n, len(persons)))
        sums = C[idx].sum(1)                                           # n x cols
        boots = pd.DataFrame(sums, columns=cols)
        for name, f in metrics.items():
            b = np.asarray(f(boots), float)
            lo, hi = np.nanpercentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            out.append(dict(zip(group_cols, key), metric=name, estimate=float(f(tot)), ci_low=lo, ci_high=hi, n_persons=len(persons)))
    return pd.DataFrame(out)
