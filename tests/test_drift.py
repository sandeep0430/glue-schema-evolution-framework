"""Semantic drift statistics: PSI, the two sample KS test, and their thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema_guard.drift import (
    categorical_drift,
    numeric_drift,
    population_stability_index,
)


def _normal(seed: int, size: int = 3000, loc: float = 100.0, scale: float = 20.0):
    return pd.Series(np.random.default_rng(seed).normal(loc, scale, size))


def test_psi_of_a_distribution_against_itself_is_zero():
    values = np.random.default_rng(1).normal(50, 5, 5000)
    assert population_stability_index(values, values) == 0.0


def test_psi_grows_with_the_size_of_the_shift():
    reference = np.random.default_rng(2).normal(100, 10, 5000)
    small = np.random.default_rng(3).normal(102, 10, 5000)
    large = np.random.default_rng(4).normal(200, 10, 5000)
    assert population_stability_index(reference, small) < population_stability_index(
        reference, large
    )


def test_psi_handles_a_constant_reference_without_dividing_by_zero():
    reference = np.full(500, 7.0)
    assert population_stability_index(reference, np.full(500, 7.0)) == 0.0
    assert population_stability_index(reference, np.full(500, 9.0)) > 0


def test_psi_of_empty_input_is_zero():
    assert population_stability_index(np.array([]), np.array([1.0, 2.0])) == 0.0


def test_two_samples_from_the_same_distribution_do_not_drift():
    result = numeric_drift(
        "amount",
        _normal(11),
        _normal(12),
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=200,
        bins=10,
    )
    assert result.drifted is False
    assert result.psi < 0.25


def test_a_currency_unit_switch_is_detected():
    """Dollars to cents: same column, same type, values a hundred times larger."""
    reference = _normal(21)
    current = _normal(22) * 100
    result = numeric_drift(
        "amount_usd",
        reference,
        current,
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=200,
        bins=10,
    )
    assert result.drifted is True
    assert result.psi > 1.0
    assert result.ks_pvalue < 0.01
    assert result.detail["median_ratio"] > 50


def test_drift_is_not_reported_on_a_sample_too_small_to_trust():
    result = numeric_drift(
        "amount",
        _normal(31, size=50),
        _normal(32, size=50) * 100,
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=200,
        bins=10,
    )
    assert result.drifted is False
    assert "not enough rows" in result.reason
    assert result.psi is None


def test_both_conditions_are_required_before_flagging():
    """A large sample makes KS significant on a shift far too small to care about."""
    reference = _normal(41, size=60_000, loc=100.0, scale=20.0)
    current = _normal(42, size=60_000, loc=100.4, scale=20.0)
    result = numeric_drift(
        "amount",
        reference,
        current,
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=200,
        bins=10,
    )
    assert result.ks_pvalue < 0.01  # KS alone would fire here
    assert result.psi < 0.25
    assert result.drifted is False


def test_non_numeric_values_are_coerced_out_rather_than_crashing():
    reference = pd.Series(["1", "2", "3"] * 200)
    current = pd.Series(["1", "n/a", "3"] * 200)
    result = numeric_drift(
        "code",
        reference,
        current,
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=100,
        bins=5,
    )
    assert result.current_rows < len(current)


def test_categorical_drift_flags_a_renamed_category_set():
    rng = np.random.default_rng(51)
    reference = pd.Series(rng.choice(["USD", "EUR", "GBP"], 3000, p=[0.7, 0.2, 0.1]))
    current = pd.Series(rng.choice(["USD", "EUR", "JPY"], 3000, p=[0.2, 0.2, 0.6]))
    result = categorical_drift("currency", reference, current, psi_threshold=0.25, min_rows=200)
    assert result.drifted is True
    assert "JPY" in result.reason


def test_categorical_drift_is_quiet_on_a_stable_mix():
    rng = np.random.default_rng(61)
    reference = pd.Series(rng.choice(["a", "b", "c"], 4000, p=[0.5, 0.3, 0.2]))
    current = pd.Series(rng.choice(["a", "b", "c"], 4000, p=[0.5, 0.3, 0.2]))
    result = categorical_drift("letter", reference, current, psi_threshold=0.25, min_rows=200)
    assert result.drifted is False


def test_drift_result_serialises_to_json_safe_types():
    payload = numeric_drift(
        "amount",
        _normal(71),
        _normal(72) * 100,
        psi_threshold=0.25,
        ks_pvalue=0.01,
        min_rows=200,
        bins=10,
    ).to_dict()
    assert set(payload) >= {"column", "drifted", "psi", "ks_pvalue", "reason", "detail"}
    assert isinstance(payload["psi"], float)
