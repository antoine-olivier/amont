"""Confirming tests for Chantier 2: Log-CQR-PID, Antecedent Precipitation Index (API), and anti-self-poisoning detector."""
from __future__ import annotations

import datetime as dt
import numpy as np
import pytest

from amont.conformal import (
    ConformalState,
    HorizonPIDState,
    apply_log_cqr_pid,
    calibrate_interval,
    compute_regime_features,
    update_horizon_pid_state,
    winkler_interval_score,
)
from amont.detector import check_dam_sensors
from amont.forecaster import compute_antecedent_precipitation_index, sanitize_known_covariates
from amont.ingestion import fetch_station_hourly_audited


def test_log_cqr_pid_handles_zero_width_and_guarantees_monotonicity():
    # Even when raw quantiles collapse (q10 == q50 == q90 == 100.0), Log-CQR-PID still widens properly!
    st = HorizonPIDState(theta_lo=(0.05, 0.0, 0.0), theta_hi=(0.10, 0.15, 0.10))
    q10_c, q90_c, _ = apply_log_cqr_pid(100.0, 100.0, 100.0, st, phi=(1.0, 1.0, 0.5))
    assert 0.0 <= q10_c <= 100.0 <= q90_c
    assert q90_c > 110.0

    # Upper miss widens upper margin without shrinking lower margin wildly; Winkler score is finite and positive.
    st2 = update_horizon_pid_state(st, y_true=180.0, q10_raw=95.0, q50_raw=100.0, q90_raw=105.0, phi=(1.0, 1.0, 0.5))
    assert st2.theta_hi[0] > st.theta_hi[0]
    assert st2.theta_hi[1] > st.theta_hi[1]
    assert winkler_interval_score(np.array([100.0, 180.0]), np.array([90.0, 90.0]), np.array([110.0, 110.0])) > 0.0


def test_anticipatory_regime_features_trigger_on_upstream_or_rain_or_predicted_rise():
    calm = np.full(48, 100.0, dtype=np.float32)
    aux_surge = np.concatenate([np.full(40, 50.0), np.linspace(50.0, 80.0, 8)]).astype(np.float32)
    phi_calm = compute_regime_features(calm, aux_flows=[calm], future_precip_mm=np.zeros(12), q50_pred=100.0)
    assert phi_calm == (1.0, 0.0, 0.0)

    phi_aux = compute_regime_features(calm, aux_flows=[aux_surge], future_precip_mm=np.zeros(12), q50_pred=100.0)
    assert phi_aux[2] > 0.5  # upstream rise triggers precursor BEFORE dam rises

    phi_rain = compute_regime_features(calm, aux_flows=[calm], future_precip_mm=np.full(12, 2.0), q50_pred=100.0)
    assert phi_rain[2] > 0.5  # 24mm forecast rain triggers precursor

    phi_pred = compute_regime_features(calm, aux_flows=[calm], future_precip_mm=np.zeros(12), q50_pred=125.0)
    assert phi_pred[1] > 0.5  # predicted median surge triggers active_rise

    # Wired into calibrate_interval when horizon_h present in state
    cs = ConformalState(horizons={3: HorizonPIDState(theta_hi=(0.0, 0.25, 0.25))})
    lo_calm, hi_calm, _ = calibrate_interval(95.0, 100.0, 105.0, recent_flows=calm, state=cs, horizon_h=3)
    lo_pre, hi_pre, _ = calibrate_interval(
        95.0, 100.0, 105.0, recent_flows=calm, state=cs, horizon_h=3, aux_flows=[aux_surge], future_precip_mm=np.full(12, 2.0)
    )
    assert hi_pre > hi_calm and lo_pre <= 100.0 <= hi_pre


def test_antecedent_precipitation_index_survives_issue7_after_dry_spell():
    # 336 dry hours (all 0.0) followed by a 20 mm/h storm in the 12h forecast horizon
    p = np.zeros(348, dtype=np.float32)
    p[336:] = 20.0
    # Raw precipitation gets DROPPED by Issue #7 guard -> model blinded to storm
    assert sanitize_known_covariates(p[None, :], ctx_len=336) is None
    # Antecedent Precipitation Index decays smoothly (std > 0) -> survives Issue #7 AND preserves storm signal!
    api = compute_antecedent_precipitation_index(p, rho=0.99)
    cleaned = sanitize_known_covariates(api[None, :], ctx_len=336)
    assert cleaned is not None and cleaned.shape == (1, 348)
    assert cleaned[0, -1] > cleaned[0, 335] + 100.0


def test_detector_never_self_poisons_on_72h_continuous_freeze_and_catches_zero_collapse():
    rng = np.random.default_rng(7)
    n = 400
    t = np.arange(n, dtype=np.float64)
    base_aux = 80.0 + 15.0 * np.sin(t / 12.0) + rng.normal(0.0, 1.5, n)
    base_tgt = 100.0 + 18.0 * np.sin((t - 2.0) / 12.0) + rng.normal(0.0, 1.8, n)

    # Inject a continuous 72h freeze at the end of the target stream while auxiliary keeps moving
    frozen_72 = base_tgt.copy()
    frozen_72[-72:] = base_tgt[-73]
    res72 = check_dam_sensors(frozen_72, {"AUX1": base_aux}, window_hours=6)
    assert res72.is_anomaly is True and res72.reason_code == "FROZEN_SENSOR"
    assert res72.evidence["flat_hours"] >= 72

    # Sudden collapse to exact 0.0 on an active river MUST trigger UNIT_OR_BOUNDS
    zero_drop = base_tgt.copy()
    zero_drop[-1] = 0.0
    res0 = check_dam_sensors(zero_drop, {"AUX1": base_aux}, window_hours=6)
    assert res0.is_anomaly is True and res0.reason_code == "UNIT_OR_BOUNDS"
    assert res0.evidence["zero_collapse"] is True

    # Negative count from audited ingestion MUST trigger UNIT_OR_BOUNDS
    res_neg = check_dam_sensors(base_tgt, {"AUX1": base_aux}, window_hours=6, negative_rejected_count=2)
    assert res_neg.is_anomaly is True and res_neg.reason_code == "UNIT_OR_BOUNDS"


def test_ingestion_audited_surfaces_negative_discharges(monkeypatch: pytest.MonkeyPatch):
    from amont import ingestion as ing_mod

    grid_start = dt.datetime(2026, 12, 10, 0, 0, tzinfo=dt.timezone.utc)
    fake_payload = {
        "data": [
            {"date_obs": "2026-12-10T00:10:00Z", "resultat_obs": 150000.0},
            {"date_obs": "2026-12-10T01:10:00Z", "resultat_obs": -5000.0},
            {"date_obs": "2026-12-10T02:10:00Z", "resultat_obs": 160000.0},
        ],
        "next": None,
    }
    monkeypatch.setattr(ing_mod, "_http_get_json", lambda url, tries=3, timeout=30: fake_payload)
    arr, audit = fetch_station_hourly_audited("V126402401", "Q", grid_start, 4)
    assert audit["negative_rejected"] == 1
    assert arr[0] == pytest.approx(150.0)
    assert np.isnan(arr[1])
    assert arr[2] == pytest.approx(160.0)
