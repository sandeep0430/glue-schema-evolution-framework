"""Semantic drift detection: the column kept its name and its type but changed meaning.

Schema tooling generally stops at the type system. That leaves the worst class of incident
uncaught: an upstream team switches an amount column from dollars to cents, or a status
code set is renumbered. The column is still INT, every type check passes, and the revenue
dashboard is wrong by a factor of 100 until somebody notices.

Two statistics are computed against a reference sample of the previous accepted batch:

* Population Stability Index (PSI). Bins the reference into quantiles, compares the
  proportion of the incoming batch falling in each bin. Standard reading from credit risk
  monitoring: below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 significant shift.
* Two sample Kolmogorov Smirnov test. Distribution free, sensitive to shape as well as
  location, and it gives a p value so the threshold is interpretable.

Both are reported. A column is flagged only when PSI clears its threshold *and* the KS p
value is below its threshold. Requiring both is what keeps the false positive rate usable:
KS alone is famously trigger happy at large n, since a trivially small distribution change
becomes "significant" once the sample is big enough.

Categorical columns use the same PSI formula over observed category frequencies, plus a
check for categories that are entirely new relative to the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

EPSILON = 1e-6


@dataclass(frozen=True)
class DriftResult:
    """Outcome of the drift test for a single column."""

    column: str
    drifted: bool
    psi: float | None
    ks_statistic: float | None
    ks_pvalue: float | None
    reference_rows: int
    current_rows: int
    reason: str
    detail: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "drifted": self.drifted,
            "psi": None if self.psi is None else round(self.psi, 6),
            "ks_statistic": None if self.ks_statistic is None else round(self.ks_statistic, 6),
            "ks_pvalue": None if self.ks_pvalue is None else float(f"{self.ks_pvalue:.6g}"),
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "reason": self.reason,
            "detail": {k: float(f"{v:.6g}") for k, v in self.detail.items()},
        }


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI of ``current`` against ``reference`` using quantile bins of the reference.

    Bin edges come from the reference so the reference distribution is roughly uniform
    across bins by construction. Empty bins are floored at EPSILON: without that floor a
    single empty bin sends PSI to infinity, which is technically true and practically
    useless for ranking columns by how suspicious they are.
    """
    if reference.size == 0 or current.size == 0:
        return 0.0
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size < 2:
        # Reference is a single constant value. Drift is then "did anything move off it".
        moved = float(np.mean(current != edges[0])) if edges.size else 0.0
        return 0.0 if moved == 0 else 10.0 * moved
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.maximum(ref_counts / reference.size, EPSILON)
    cur_pct = np.maximum(cur_counts / current.size, EPSILON)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _numeric(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    return values.dropna().to_numpy(dtype="float64")


def numeric_drift(
    column: str,
    reference: pd.Series,
    current: pd.Series,
    psi_threshold: float,
    ks_pvalue: float,
    min_rows: int,
    bins: int,
) -> DriftResult:
    ref = _numeric(reference)
    cur = _numeric(current)
    if ref.size < min_rows or cur.size < min_rows:
        return DriftResult(
            column=column,
            drifted=False,
            psi=None,
            ks_statistic=None,
            ks_pvalue=None,
            reference_rows=int(ref.size),
            current_rows=int(cur.size),
            reason=f"not enough rows for a trustworthy test (need {min_rows} on both sides)",
        )
    psi = population_stability_index(ref, cur, bins=bins)
    ks = stats.ks_2samp(ref, cur)
    drifted = psi >= psi_threshold and float(ks.pvalue) < ks_pvalue
    ref_median = float(np.median(ref))
    cur_median = float(np.median(cur))
    ratio = cur_median / ref_median if ref_median not in (0.0,) else float("nan")
    if drifted:
        reason = (
            f"PSI {psi:.3f} at or above {psi_threshold} and KS p={ks.pvalue:.2e} "
            f"below {ks_pvalue}; median moved {ref_median:.4g} to {cur_median:.4g}"
        )
    elif psi >= psi_threshold:
        reason = f"PSI {psi:.3f} elevated but KS p={ks.pvalue:.2e} is not significant"
    else:
        reason = f"PSI {psi:.3f} below threshold {psi_threshold}"
    return DriftResult(
        column=column,
        drifted=drifted,
        psi=psi,
        ks_statistic=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
        reference_rows=int(ref.size),
        current_rows=int(cur.size),
        reason=reason,
        detail={
            "reference_median": ref_median,
            "current_median": cur_median,
            "median_ratio": ratio,
            "reference_mean": float(np.mean(ref)),
            "current_mean": float(np.mean(cur)),
        },
    )


def categorical_drift(
    column: str,
    reference: pd.Series,
    current: pd.Series,
    psi_threshold: float,
    min_rows: int,
) -> DriftResult:
    ref = reference.dropna().astype("string")
    cur = current.dropna().astype("string")
    if len(ref) < min_rows or len(cur) < min_rows:
        return DriftResult(
            column=column,
            drifted=False,
            psi=None,
            ks_statistic=None,
            ks_pvalue=None,
            reference_rows=int(len(ref)),
            current_rows=int(len(cur)),
            reason=f"not enough rows for a trustworthy test (need {min_rows} on both sides)",
        )
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_pct = np.array([max((ref == c).mean(), EPSILON) for c in categories])
    cur_pct = np.array([max((cur == c).mean(), EPSILON) for c in categories])
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    unseen = sorted(set(cur.unique()) - set(ref.unique()))
    drifted = psi >= psi_threshold
    if drifted:
        reason = f"category PSI {psi:.3f} at or above {psi_threshold}"
        if unseen:
            reason += f"; unseen categories {unseen[:5]}"
    else:
        reason = f"category PSI {psi:.3f} below threshold {psi_threshold}"
    return DriftResult(
        column=column,
        drifted=drifted,
        psi=psi,
        ks_statistic=None,
        ks_pvalue=None,
        reference_rows=int(len(ref)),
        current_rows=int(len(cur)),
        reason=reason,
        detail={
            "distinct_reference": float(ref.nunique()),
            "distinct_current": float(cur.nunique()),
        },
    )
